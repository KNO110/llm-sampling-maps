"""Terminal and JSON interfaces for local sampling maps."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import platform
import re
import signal
import sys
import tempfile
import time
import webbrowser
from contextlib import nullcontext
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from . import __version__, _core
from .audit import audit_heads
from .backends import Synthetic
from .builder import MapBuilder
from .checkpoint import CheckpointStore, progress
from .domain import NAMES, Domain
from .grading import Checker
from .llama import LlamaCpp
from .map import SamplingMap
from .replay import ReusedHeads, replay
from .reports import describe, examples, examples_root, map_path, point_info, short_changes
from .snapshot import checkpoint_map
from .storage import MapReader, check_destination, require
from .terminal import color, hint, render, safe
from .thinking import FinalChecker, thinking_opened


def config_file(path):
    path = Path(path).resolve()
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    require(
        set(cfg)
        <= {"model", "domain", "generation", "limits", "checker", "output", "benchmark", "chat"},
        "unrecognized configuration section",
    )
    for group, key in [("model", "model"), ("output", "checkpoint"), ("output", "map")]:
        require(isinstance(cfg.get(group, {}), dict), f"expected a [{group}] table")
        if key in cfg.get(group, {}):
            require(
                isinstance(cfg[group][key], str) and cfg[group][key].strip(),
                f"expected a path for {group}.{key}",
            )
            cfg[group][key] = str((path.parent / cfg[group][key]).resolve())
    for section, table in cfg.items():
        require(isinstance(table, dict), f"expected a [{section}] table")
    if "reuse" in cfg.get("limits", {}):
        require(
            isinstance(cfg["limits"]["reuse"], str) and cfg["limits"]["reuse"].strip(),
            "expected a path for limits.reuse",
        )
        cfg["limits"]["reuse"] = str((path.parent / cfg["limits"]["reuse"]).resolve())
    if "output" in cfg:
        require(
            set(cfg["output"]) <= {"map", "checkpoint"},
            "unknown output option, use output.map or output.checkpoint",
        )
    return cfg


def domain_from(config):
    axes = {}
    for name, spec in config.items():
        require(name in NAMES, "unknown axis")
        if isinstance(spec, dict):
            if list(spec) == ["grid"]:
                axes[name] = list(spec["grid"])
            elif list(spec) == ["range"]:
                axes[name] = tuple(spec["range"])
            else:
                raise ValueError(f"{name} requires a range or grid")
        elif isinstance(spec, list):
            raise TypeError(f"specify {name}.grid or {name}.range explicitly")
        else:
            axes[name] = spec
    return Domain(**axes)


def create_model(spec):
    args = dict(spec)
    kind = args.pop("backend", "llama.cpp")
    if kind == "synthetic":
        return Synthetic(**args)
    if kind in ("llama.cpp", "cuda-tree"):
        require("library_dir" not in args, "use LSM_LLAMA_LIB for trusted native libraries")
        if kind == "cuda-tree":
            from .cuda_tree import CudaTree

            return CudaTree(**args)
        return LlamaCpp(**args)
    if kind == "transformers":
        from .transformers import Transformers

        return Transformers(**args)
    raise ValueError("unknown backend")


def run(cfg, goal, overrides, resume=None, model=None):
    require(goal in ("build", "search", "stability"), "invalid generation command")
    require(isinstance(cfg.get("model"), dict), "missing [model] table")
    require(isinstance(cfg.get("generation"), dict), "missing [generation] table")
    domain = domain_from(cfg.get("domain", {}))
    output = cfg.get("output", {})
    checkpoint = resume or output.get("checkpoint")
    require(
        "mode" not in cfg["model"] and "strategy" not in cfg["model"],
        "set mode and strategy in [generation], not [model]",
    )
    if path := output.get("map"):
        check_destination(
            path,
            sources=(cfg["model"].get("model"),),
            checkpoints=(checkpoint, overrides.get("reuse", cfg.get("limits", {}).get("reuse"))),
        )
    if (
        checkpoint
        and not (
            resume
            or overrides.get("resume_if_exists")
            or cfg["generation"].get("resume_if_exists")
            or cfg.get("limits", {}).get("resume_if_exists")
        )
        and Path(checkpoint).exists()
    ):
        raise FileExistsError(
            f"Checkpoint already exists at {checkpoint}. Use --resume-if-exists to continue or choose a new checkpoint."
        )
    opts = dict(cfg["generation"])
    require("chat" in cfg or "prompt" in opts, "add generation.prompt or a [chat] table")
    mode = opts.pop("mode", "strict")
    strategy = opts.pop("strategy", None)
    prefix_pruning = opts.pop("prefix_pruning", False)
    checker = Checker(**cfg["checker"]) if "checker" in cfg else None
    require(goal != "search" or checker, "add a [checker] table to search for a verdict change")
    backend = model or create_model(cfg["model"])
    thinking = None
    if "chat" in cfg:
        require(
            "prompt" not in opts and hasattr(backend, "render_chat"),
            "use either explicit chat or a raw prompt with a compatible backend",
        )
        opts["prompt"] = backend.render_chat(**cfg["chat"])
        thinking = cfg["chat"].get("thinking", True)
        if checker:
            checker = FinalChecker(checker, thinking, thinking_opened(opts["prompt"]))
    limits = dict(cfg.get("limits", {}))
    limits.update(overrides)
    for key in ("record_heads", "resume_if_exists"):
        if key in opts:
            limits.setdefault(key, opts.pop(key))
    reuse = limits.pop("reuse", None)
    require(not reuse or mode == "strict", "reuse requires strict execution")
    if reuse:
        backend = ReusedHeads(backend, reuse)
    builder = MapBuilder(
        backend,
        domain,
        mode,
        strategy=strategy,
        checker=checker,
        thinking=thinking,
        prefix_pruning=prefix_pruning,
        solver_visits=limits.pop("solver_visits", 8000000),
        solver_fragments=limits.pop("solver_fragments", 1000000),
    )
    if checkpoint:
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    old = {}
    for s in (signal.SIGINT, signal.SIGTERM):
        old[s] = signal.signal(s, builder.request_stop)
    try:
        with backend if reuse else nullcontext():
            if resume:
                builder.resume(checkpoint, **limits)
            else:
                getattr(builder, goal)(**opts, checkpoint=checkpoint, config=cfg, **limits)
        m = builder.last_map
        report = builder.last_report or m.summary()
        if checkpoint:
            report["checkpoint"] = str(checkpoint)
        if path := output.get("map"):
            start = time.perf_counter()
            m.save(path)
            report["map"] = str(path)
            report["save_s"] = time.perf_counter() - start
        return report
    finally:
        for s, callback in old.items():
            signal.signal(s, callback)


def viewer_file():
    reader = Path(__file__).with_name("viewer.html")
    if not reader.is_file():
        reader = Path(__file__).resolve().parents[2] / "viewer" / "dist" / "index.html"
    if not reader.is_file():
        raise FileNotFoundError(
            "Viewer unavailable. Install a release wheel or run npm ci --prefix viewer, npm run build --prefix viewer and python -m pip install . in the source checkout."
        )
    return reader


def save_page(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        tmp.write_bytes(content)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def html(path, dest, include=None, *, display_names=None):
    """Embed a validated binary container. No generated text enters HTML markup."""
    reader = viewer_file()
    if path is None:
        require(not include, "specify a main map before including more files")
        target = check_destination(dest, sources=(reader,), html=True)
        return save_page(target, reader.read_bytes())
    path = Path(path).resolve()
    maps = [path, *[Path(p).resolve() for p in (include or [])]]
    if sum(f.stat().st_size for f in maps) > 64 << 20:
        raise ValueError(
            "HTML export is limited to 64 MiB. Open local files in the standalone viewer."
        )
    records = []
    if display_names is None:
        display_names = [f.name for f in maps]
    require(
        len(display_names) == len(maps) and all(isinstance(n, str) and n for n in display_names),
        "expected one display name for each file",
    )
    for f, name in zip(maps, display_names):
        SamplingMap.open(f)
        records.append([name, base64.b64encode(f.read_bytes()).decode("ascii")])
    if len(records) == 1:
        payload = (
            f'<script type="application/octet-stream" id="embedded-map">{records[0][1]}</script>'
        )
    else:
        data = (
            json.dumps(records, ensure_ascii=True, separators=(",", ":"))
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
        )
        payload = f'<script type="application/json" id="embedded-collection">{data}</script>'
    base = reader.read_text(encoding="utf8")
    # An export contains only the requested maps, never the demo collection.
    base = re.sub(r'<script id="lsm-examples" type="application/json">[^<]*</script>', "", base)
    require(base.count("<!--LSM_DATA-->") == 1, "missing standalone viewer mount")
    target = check_destination(dest, sources=(*maps, reader), html=True)
    return save_page(target, base.replace("<!--LSM_DATA-->", payload).encode())


def doctor():
    """Check capabilities locally. Do not initialize a GPU or load a user model."""
    _core.validate()
    probe = MapBuilder(Synthetic(2), Domain([0.6, 1.0], 0.95, 0)).build("Test")
    require(probe.complete and probe.verify(), "core probe failed")
    notes = []
    try:
        viewer_file()
        viewer = "Ready"
    except FileNotFoundError:
        viewer = "Missing"
        notes.append(
            "For HTML export, install a release wheel or build the viewer before pip install."
        )
    llama = importlib.util.find_spec("sampling_maps._llama") is not None
    if not llama:
        notes.append("For GGUF inference, build the adapter with the pinned llama.cpp revision.")
    try:
        count = len(examples())
    except FileNotFoundError:
        count = 0
    return {
        "version": __version__,
        "python": platform.python_version(),
        "core": "Verified",
        "rng": _core.native_profile(),
        "viewer": viewer,
        "examples": count,
        "llama": "Adapter installed (runtime untested)" if llama else "Optional adapter missing",
        "transformers": "Installed"
        if all(importlib.util.find_spec(name) for name in ("transformers", "torch", "safetensors"))
        else "Optional extra missing",
        "mcp": "Installed" if importlib.util.find_spec("mcp") else "Optional extra missing",
        "hints": notes,
    }


def init_config(a):
    dest = a.path.resolve()
    require(dest.suffix.lower() == ".toml", "choose a .toml filename")
    require(not a.gpu_layers or a.model, "--gpu-layers requires --model")
    require(a.gpu_layers >= 0, "--gpu-layers cannot be negative")
    name = dest.stem
    if a.model:
        source = a.model.resolve()
        model = f'backend = "llama.cpp"\nmodel = {json.dumps(source.as_posix(), ensure_ascii=False)}\ngpu_layers = {a.gpu_layers}\ncontext = 18432\nkv = "f16"'
        instruction = '[chat]\nthinking = true\nuser = "Solve 37 times 9. End with a separate line containing #### and the integer answer."'
        prompt = ""
        checker = 'kind = "gsm8k"\nexpected = 333'
    else:
        model = 'backend = "synthetic"\nlength = 4'
        instruction = ""
        prompt = 'prompt = "Test"'
        checker = 'kind = "contains"\nexpected = "Paris"'
    body = f"""[model]
{model}

{instruction}

[domain]
temperature.grid = [0.55, 0.6, 0.7, 0.8, 0.9, 1.0]
top_p.grid = [0.93, 0.95, 0.97]
min_p = 0.0

[generation]
{prompt}
seed = 42
top_k = 20
max_tokens = {16384 if a.model else 16}
mode = "strict"
anchor = [0.6, 0.95, 0.0]
record_heads = true

[checker]
{checker}

[limits]
max_seconds = 300

[output]
map = {json.dumps("out/" + name + ".lsmap", ensure_ascii=False)}
checkpoint = {json.dumps("out/" + name + ".lsmwork", ensure_ascii=False)}
"""
    body = body.replace("\n\n\n\n", "\n\n").replace("[generation]\n\n", "[generation]\n")
    tomllib.loads(body)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(body)
    return {
        "config": str(dest),
        "backend": "llama.cpp" if a.model else "synthetic",
        "next": f'lsm build "{a.path}"',
    }


def dispatch(a):
    op = a.command
    if op == "examples":
        return examples()
    if op == "doctor":
        return doctor()
    if op == "init":
        return init_config(a)
    if op == "mcp":
        from .agent import serve

        return serve(a.maps, a.examples, a.allow_text, a.config)
    if op in ("build", "search", "stability", "resume"):
        overrides = {
            k: getattr(a, k)
            for k in (
                "max_nodes",
                "max_seconds",
                "max_regions",
                "solver_visits",
                "solver_fragments",
                "max_ram_gib",
            )
            if getattr(a, k) is not None
        }
        if getattr(a, "compact", False):
            overrides["compact"] = True
        if getattr(a, "record_heads", False):
            overrides["record_heads"] = True
        if getattr(a, "resume_if_exists", False):
            overrides["resume_if_exists"] = True
        if a.reuse:
            overrides["reuse"] = a.reuse
        if getattr(a, "progress", False):

            def show(s):
                print(
                    f"  {s['seconds']:8.1f} s    {s['nodes']:,} prefixes    {s['pending']:,} pending",
                    file=sys.stderr,
                    flush=True,
                )

            overrides["progress"] = show
        if op == "resume":
            if a.resume_order:
                overrides["resume_order"] = a.resume_order
            manifest = CheckpointStore.read_manifest(a.path)
            require(
                isinstance(manifest.get("config"), dict),
                "resume this Python checkpoint with the same MapBuilder",
            )
            return run(manifest["config"], manifest["task"]["goal"], overrides, a.path)
        cfg = config_file(a.path)
        require("generation" in cfg, "missing [generation] table")
        for field in ("max_tokens", "seed"):
            if (value := getattr(a, field)) is not None:
                cfg["generation"][field] = value
        if a.output:
            cfg.setdefault("output", {})["map"] = str(a.output.resolve())
        if a.checkpoint:
            cfg.setdefault("output", {})["checkpoint"] = str(a.checkpoint.resolve())
        if getattr(a, "compact", False):
            require(
                not (a.record_heads or a.resume_if_exists or a.checkpoint),
                "compact stability cannot record or resume a checkpoint",
            )
            drop_checkpoint(cfg)
            # A compact certificate should not replace a previous full map.
            if not a.output and (path := cfg.get("output", {}).get("map")):
                cfg["output"]["map"] = str(Path(path).with_suffix(".stability.lsmap"))
        if dest := cfg.get("output", {}).get("map"):
            check_destination(dest, sources=(a.path,))
        return run(cfg, op, overrides)
    if op == "calibrate":
        return {
            "expf": _core.calibrate(False),
            "logf": _core.calibrate(True),
            **({"expf_tail": _core.calibrate_tail()} if a.tail else {}),
            "rng": _core.native_profile(),
        }
    if op == "benchmark":
        cfg = config_file(a.path)
        spec = cfg.pop("benchmark", {})
        drop_checkpoint(cfg)
        cfg.pop("output", None)
        require(
            "model" in cfg and "generation" in cfg,
            "benchmark needs [model] and [generation] tables",
        )
        model = create_model(cfg["model"])
        rows = []
        for seed in spec.get("seeds", [cfg["generation"].get("seed", 42)]):
            for length in spec.get("lengths", [cfg["generation"].get("max_tokens", 16)]):
                cfg["generation"].update(seed=seed, max_tokens=length)
                for goal in spec.get("methods", ["build", "stability"]):
                    require(goal in ("build", "stability", "search"), "invalid benchmark method")
                    rows.append(
                        {
                            "method": goal,
                            "seed": seed,
                            "limit": length,
                            "report": run(cfg, goal, {}, model=model),
                        }
                    )
        return {"results": rows}
    if op == "inspect":
        return MapReader(a.path).meta
    if op == "status":
        return progress(a.path)
    if op == "audit":
        model = create_model(config_file(a.config)["model"]) if a.config else None
        return audit_heads(a.path, model, max_seconds=a.max_seconds, max_probes=a.max_probes)
    if op == "replay":
        check_destination(a.output, sources=(a.domain,), checkpoints=(a.path,))
        domain = None
        if a.domain:
            config = config_file(a.domain)
            require("domain" in config, "expected [domain] in replay configuration")
            domain = domain_from(config["domain"])
        result = replay(a.path, domain, anchor=a.anchor, max_regions=a.max_regions)
        result.save(a.output)
        return {"map": str(a.output), **result.summary()}
    if op == "snapshot":
        check_destination(a.output, sources=(a.model,), checkpoints=(a.path,))
        result = checkpoint_map(a.path, limit=a.limit, model=a.model, partial=a.partial)
        result.save(a.output)
        return {
            "map": str(a.output),
            "max_tokens": result.metadata["max_tokens"],
            **result.summary(),
        }
    if op in ("view", "export"):
        dest = a.output
        if dest is None:
            if op == "view":
                dest = Path(tempfile.mkdtemp(prefix="lsm-")) / "viewer.html"
            elif a.path is None:
                dest = Path("llm-sampling-maps.html")
            else:
                source = Path(a.path.name) if a.path.parent == examples_root() else a.path
                dest = source.with_suffix(".html")
        target = html(a.path, dest, a.include)
        opened = webbrowser.open(target.as_uri()) if op == "view" else False
        return {"file": str(target), "opened": opened}
    m = SamplingMap.open(a.path)
    if op == "summary":
        return describe(m, a.top)
    if op == "verify":
        return {"valid": True, **m.summary()}
    if op == "window":
        check_destination(a.output, sources=(a.path,))
        part = m.completed_window(a.anchor, shape=a.shape, max_seconds=a.max_seconds)
        if part is None:
            raise ValueError("the anchor is unknown")
        part.save(a.output)
        return {"map": str(a.output), "window": part.metadata["window"], **part.summary()}
    if op == "compare":
        return m.compare(
            SamplingMap.open(a.other),
            allow_different_profiles=a.cross_profile,
            numeric=a.numeric,
            field=a.field,
            transitions=a.transitions,
        )
    if op == "measure":
        return m.measures()
    if op == "growth":
        return m.growth(a.limits)
    if op == "query":
        args = (a.temperature, a.top_p, a.min_p)
        if a.point:
            require(all(v is None for v in args), "use --point or individual coordinate flags")
            args = a.point
        if a.brief:
            if a.stability:
                return {**point_info(m, *args), "changes": short_changes(m.stability(*args))}
            return point_info(m, *args)
        return m.stability(*args) if a.stability else m.lookup(*args)
    raise ValueError("unknown command")


COMMANDS = {
    "Start here": {
        "examples": "List the included model runs",
        "view": "Open a map or the example gallery in a browser",
        "doctor": "Check the installation without starting inference",
        "init": "Write a new TOML configuration without overwriting existing files",
    },
    "Inspect saved maps": {
        "summary": "Show coverage, grades, axes and the largest answers",
        "query": "Look up a point or its nearest changes",
        "compare": "Compare two maps on identical axes",
        "measure": "Measure each answer by numerical volume and coordinate count",
        "growth": "Count distinct prefixes and outputs at shorter lengths",
        "verify": "Verify checksums, regions and coverage",
        "inspect": "Read the manifest without loading answers",
        "export": "Save a standalone HTML file with optional comparison maps",
        "window": "Extract a complete region around a reference point",
    },
    "Generate and recover": {
        "build": "Build a map from a trusted configuration",
        "stability": "Find the nearest token change on a single trajectory",
        "search": "Find the nearest change in a checker's verdict",
        "status": "Read committed checkpoint progress",
        "resume": "Continue a trusted interrupted run",
        "snapshot": "Recover a partial or shorter map without inference",
        "replay": "Apply saved score heads to a different domain",
        "audit": "Plan or verify reference runs covering recorded heads",
    },
    "Integrate and measure": {
        "mcp": "Serve selected maps to an agent over local standard input and output",
        "benchmark": "Time methods, seeds and token limits in a TOML file",
        "calibrate": "Check native floating-point functions and RNG",
    },
}


def drop_checkpoint(cfg):
    cfg.get("output", {}).pop("checkpoint", None)
    for section in ("generation", "limits"):
        for name in ("resume_if_exists", "record_heads"):
            cfg.get(section, {}).pop(name, None)


def map_argument(text):
    try:
        return map_path(text)
    except (OSError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_point(text):
    try:
        t, p, m = (float(v) for v in text.split(","))
        return t, p, m
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected three comma-separated coordinates, e.g. 0.6,0.95,0"
        ) from exc


class UsageError(ValueError):
    """Invalid command syntax, with the usage exit code."""


class CommandParser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(f"{message.rstrip('.')}. Run {self.prog} --help for usage.")


def formats(p):
    group = p.add_mutually_exclusive_group()
    for flag, description in (
        ("json", "one JSON value for scripts (automatic when piped)"),
        ("pretty", "indented JSON"),
        ("text", "readable terminal report (automatic in a terminal)"),
    ):
        group.add_argument(
            "--" + flag,
            dest="display",
            action="store_const",
            const=flag,
            default=argparse.SUPPRESS,
            help=description,
        )


def parser():
    commands = {key: v for entries in COMMANDS.values() for key, v in entries.items()}
    menu = "\n\n".join(
        title + "\n" + "\n".join(f"  {k:<13} {v}" for k, v in entries.items())
        for title, entries in COMMANDS.items()
    )
    p = CommandParser(
        prog="lsm",
        description="LLM Sampling Maps  |  Explore temperature, top-p and min-p\n\n" + menu,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog="Try offline\n  lsm view\n  lsm summary demo:power\n  lsm query demo:power --stability --brief --json\n  lsm init study.toml\n\nUse lsm COMMAND --help for options.",
    )
    p.add_argument("--version", action="version", version=__version__)
    formats(p)
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND", help=argparse.SUPPRESS)
    for op, desc in commands.items():
        a = sub.add_parser(op, description=desc + ".", allow_abbrev=False)
        formats(a)
        if op in ("examples", "doctor"):
            continue
        if op == "mcp":
            a.add_argument("maps", nargs="*", help="local .lsmap file or demo:NAME, in order")
            a.add_argument(
                "--examples", action="store_true", help="include all reviewed example maps"
            )
            a.add_argument(
                "--allow-text",
                action="store_true",
                help="also expose bounded excerpts of completed final answers",
            )
            a.add_argument(
                "--config", action="store_true", help="print a JSON client configuration and exit"
            )
            continue
        if op == "init":
            a.add_argument(
                "path",
                type=Path,
                nargs="?",
                default=Path("study.toml"),
                help="new TOML path (default study.toml)",
            )
            a.add_argument(
                "--model",
                type=Path,
                help="local GGUF for a thinking run (default synthetic demonstration)",
            )
            a.add_argument(
                "--gpu-layers",
                type=int,
                default=0,
                help="number of GGUF layers to offload (default 0)",
            )
            continue
        if op == "calibrate":
            a.add_argument(
                "--tail", action="store_true", help="also scan exponent arguments below -128"
            )
        elif op in ("build", "stability", "search", "benchmark"):
            a.add_argument("path", metavar="CONFIG", type=Path, help="trusted TOML file")
        elif op in ("status", "resume", "snapshot", "replay", "audit"):
            a.add_argument("path", metavar="WORK", type=Path, help="trusted .lsmwork directory")
        else:
            a.add_argument(
                "path",
                type=map_argument,
                metavar="MAP",
                nargs="?" if op in ("view", "export") else None,
                help="saved .lsmap file or demo:NAME from lsm examples",
            )
        if op == "summary":
            a.add_argument(
                "--top", type=int, default=5, help="largest answers to include, 0 to 50 (default 5)"
            )
        if op in ("build", "search", "stability", "resume"):
            a.add_argument("--reuse", type=Path, help="reuse strict heads from another checkpoint")
            a.add_argument(
                "--progress", action="store_true", help="report checkpoint updates on stderr"
            )
            a.add_argument(
                "--max-nodes", type=int, help="cumulative prefix limit, including previous attempts"
            )
            a.add_argument(
                "--max-seconds", type=float, help="time budget for the current attempt in seconds"
            )
            a.add_argument("--max-regions", type=int, help="maximum number of partition regions")
            a.add_argument(
                "--max-ram-gib", type=float, help="stop at the resident memory limit in GiB"
            )
            a.add_argument(
                "--solver-visits", type=int, help="interval solver visit limit per prefix"
            )
            a.add_argument(
                "--solver-fragments", type=int, help="interval solver fragment limit per prefix"
            )
        if op == "query":
            a.add_argument(
                "--point",
                type=parse_point,
                metavar="T,P,M",
                help="paste three comma-separated coordinates from the viewer",
            )
            for k in NAMES:
                a.add_argument(
                    "--" + k.replace("_", "-"),
                    type=float,
                    help="use this value instead of the recorded reference",
                )
            a.add_argument(
                "--stability",
                action="store_true",
                help="find token, final text and verdict changes",
            )
            a.add_argument(
                "--brief",
                action="store_true",
                help="omit output text, token arrays and directional details",
            )
        if op == "growth":
            a.add_argument("--limits", type=int, nargs="+", help="one or more shorter token limits")
        if op == "stability":
            a.add_argument(
                "--compact", action="store_true", help="use a single path without checkpointing"
            )
        if op == "audit":
            a.add_argument(
                "--config",
                type=Path,
                help="load this trusted model configuration to execute the plan",
            )
            a.add_argument(
                "--max-seconds", type=float, help="time budget for the current attempt in seconds"
            )
            a.add_argument("--max-probes", type=int, help="maximum reference runs to execute")
        if op in ("build", "stability", "search"):
            a.add_argument("-o", "--output", type=Path, help="override the output map path")
            a.add_argument("--checkpoint", type=Path, help="override the checkpoint directory")
            a.add_argument("--seed", type=int, help="override the generation seed")
            a.add_argument("--max-tokens", type=int, help="override the token limit")
            a.add_argument(
                "--record-heads",
                action="store_true",
                help="write top-k IDs and scores to the checkpoint",
            )
            a.add_argument(
                "--resume-if-exists",
                action="store_true",
                help="continue a matching checkpoint or start a fresh run if absent",
            )
        if op == "replay":
            a.add_argument(
                "--domain", type=Path, help="read only the [domain] section of a TOML file"
            )
            a.add_argument(
                "--anchor",
                type=float,
                nargs=3,
                metavar=("T", "TOP_P", "MIN_P"),
                help="reference coordinates",
            )
            a.add_argument(
                "--max-regions", type=int, default=2000000, help="maximum regions (default 2000000)"
            )
            a.add_argument("-o", "--output", help="destination file", type=Path, required=True)
        if op == "resume":
            a.add_argument(
                "--resume-order", choices=["dfs", "volume", "prefix_order", "progressive"]
            )
        if op == "window":
            a.add_argument("-o", "--output", help="destination file", type=Path, required=True)
            a.add_argument(
                "--anchor",
                type=float,
                nargs=3,
                metavar=("T", "TOP_P", "MIN_P"),
                help="reference coordinates",
            )
            a.add_argument("--shape", choices=["radius", "points", "numeric"], default="radius")
            a.add_argument(
                "--max-seconds", type=float, help="time budget for the current attempt in seconds"
            )
        if op == "snapshot":
            a.add_argument("-o", "--output", help="destination file", type=Path, required=True)
            a.add_argument("--limit", type=int, help="output tokens fully covered by this snapshot")
            a.add_argument("--model", type=Path, help="trusted GGUF for vocabulary-only decoding")
            a.add_argument(
                "--partial",
                action="store_true",
                help="export all completed full-length answers without loading a tokenizer",
            )
        if op == "compare":
            a.add_argument(
                "--transitions",
                action="store_true",
                help="with --field verdict, split pass and fail transitions from MAP to OTHER",
            )
            a.add_argument(
                "other", type=map_argument, metavar="OTHER", help="second .lsmap file or demo:NAME"
            )
            a.add_argument(
                "--cross-profile",
                action="store_true",
                help="allow different profiles or seeds, after checking compatibility",
            )
            a.add_argument("--field", choices=["token", "final_text", "verdict"], default="token")
            a.add_argument(
                "--numeric", action="store_true", help="report exact fractions of numeric volume"
            )
        if op in ("export", "view"):
            a.add_argument("-o", "--output", help="destination file", type=Path)
            a.add_argument(
                "--include",
                type=map_argument,
                nargs="+",
                help="additional maps for the offline collection",
            )
            a.add_argument("--format", choices=["html"], default="html")
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cli = parser()
    if not argv:
        cli.print_help()
        return 0
    machine = not sys.stdout.isatty() or "--json" in argv or "--pretty" in argv
    op = None
    try:
        args = cli.parse_args(argv)
        op = args.command
        display = getattr(args, "display", "json" if machine else "text")
        machine = display != "text"
        result = dispatch(args)
        if op == "mcp" and not args.config:
            return 0
        if machine or op == "mcp":
            print(
                json.dumps(
                    result,
                    ensure_ascii=True,
                    allow_nan=False,
                    indent=2 if display == "pretty" or op == "mcp" else None,
                )
            )
        else:
            text = render(op, result, args)
            print(
                text.encode(sys.stdout.encoding or "utf-8", "backslashreplace").decode(
                    sys.stdout.encoding or "utf-8"
                )
            )
        return 0
    except BrokenPipeError:
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - command boundary returns structured errors
        advice = hint(exc, op)
        if machine:
            error = {"error": type(exc).__name__, "message": str(exc)}
            if advice:
                error["hint"] = advice
            print(json.dumps(error, ensure_ascii=True), file=sys.stderr)
        else:
            print(color("Error", "1;31", sys.stderr), safe(exc), file=sys.stderr)
            if advice:
                print("  " + advice, file=sys.stderr)
        return 2 if isinstance(exc, UsageError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
