"""Command-line entry point. Every successful operation emits one JSON value on stdout."""

from __future__ import annotations

import argparse
import base64
import json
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
from .snapshot import checkpoint_map
from .storage import MapReader, require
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
        if key in cfg.get(group, {}):
            cfg[group][key] = str((path.parent / cfg[group][key]).resolve())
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
    domain = domain_from(cfg.get("domain", {}))
    opts = dict(cfg["generation"])
    mode = opts.pop("mode", "strict")
    strategy = opts.pop("strategy", None)
    prefix_pruning = opts.pop("prefix_pruning", False)
    checker = Checker(**cfg["checker"]) if "checker" in cfg else None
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
    output = cfg.get("output", {})
    checkpoint = resume or output.get("checkpoint")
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
        if path := output.get("map"):
            start = time.perf_counter()
            m.save(path)
            report["map"] = str(path)
            report["save_s"] = time.perf_counter() - start
        return report
    finally:
        for s, callback in old.items():
            signal.signal(s, callback)


def html(path, dest, include=None, *, display_names=None):
    """Embed a validated binary container. No generated text enters HTML markup."""
    reader = Path(__file__).with_name("viewer.html")
    if not reader.is_file():
        reader = Path(__file__).resolve().parents[2] / "viewer" / "dist" / "index.html"
    if not reader.is_file():
        raise FileNotFoundError("viewer unavailable, run npm ci and npm run build in viewer/")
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
    require(base.count("<!--LSM_DATA-->") == 1, "missing standalone viewer mount")
    target = Path(dest).resolve()
    require(target not in [*maps, reader.resolve()], "choose a separate HTML path")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        base.replace(
            "<!--LSM_DATA-->",
            payload,
        ),
        encoding="utf8",
    )
    return target


def dispatch(a):
    op = a.command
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
        if op == "resume":
            if a.resume_order:
                overrides["resume_order"] = a.resume_order
            manifest = CheckpointStore.read_manifest(a.path)
            require(
                isinstance(manifest.get("config"), dict),
                "resume this Python checkpoint with the same MapBuilder",
            )
            return run(manifest["config"], manifest["task"]["goal"], overrides, a.path)
        return run(config_file(a.path), op, overrides)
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
        cfg.pop("output", None)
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
        domain = None
        if a.domain:
            config = config_file(a.domain)
            require("domain" in config, "expected [domain] in replay configuration")
            domain = domain_from(config["domain"])
        require(
            a.output.resolve()
            not in {(a.path / p).resolve() for p in ("manifest.json", "tree.sqlite3")},
            "choose a separate replay map",
        )
        result = replay(a.path, domain, anchor=a.anchor, max_regions=a.max_regions)
        result.save(a.output)
        return {"map": str(a.output), **result.summary()}
    if op == "snapshot":
        result = checkpoint_map(a.path, limit=a.limit, model=a.model, partial=a.partial)
        result.save(a.output)
        return {
            "map": str(a.output),
            "max_tokens": result.metadata["max_tokens"],
            **result.summary(),
        }
    if op in ("view", "export"):
        dest = a.output or (
            Path(tempfile.mkdtemp(prefix="lsm-")) / "viewer.html"
            if op == "view"
            else a.path.with_suffix(".html")
        )
        target = html(a.path, dest, a.include)
        opened = webbrowser.open(target.as_uri()) if op == "view" else False
        return {"file": str(target), "opened": opened}
    m = SamplingMap.open(a.path)
    if op == "verify":
        return {"valid": True, **m.summary()}
    if op == "window":
        part = m.completed_window(a.anchor, shape=a.shape, max_seconds=a.max_seconds)
        if part is None:
            raise ValueError("the anchor is unknown")
        require(a.output.resolve() != a.path.resolve(), "choose a separate window file")
        part.save(a.output)
        return {"map": str(a.output), "window": part.metadata["window"], **part.summary()}
    if op == "compare":
        return m.compare(
            SamplingMap.open(a.other),
            allow_different_profiles=a.cross_profile,
            numeric=a.numeric,
            field=a.field,
        )
    if op == "measure":
        return m.measures()
    if op == "growth":
        return m.growth(a.limits)
    if op == "query":
        args = (a.temperature, a.top_p, a.min_p)
        return m.stability(*args) if a.stability else m.lookup(*args)
    raise ValueError("unknown command")


def parser():
    p = argparse.ArgumentParser(prog="lsm", description="Build and inspect exact sampling maps")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    for op in (
        "build",
        "search",
        "stability",
        "resume",
        "status",
        "audit",
        "window",
        "snapshot",
        "replay",
        "inspect",
        "verify",
        "query",
        "compare",
        "measure",
        "growth",
        "benchmark",
        "view",
        "export",
        "calibrate",
    ):
        a = sub.add_parser(op)
        if op != "calibrate":
            a.add_argument("path", type=Path)
        else:
            a.add_argument(
                "--tail", action="store_true", help="also scan exponent arguments below -128"
            )
        if op in ("build", "search", "stability", "resume"):
            a.add_argument("--reuse", type=Path, help="reuse strict heads from another checkpoint")
            a.add_argument("--max-nodes", type=int)
            a.add_argument("--max-seconds", type=float)
            a.add_argument("--max-regions", type=int)
            a.add_argument("--max-ram-gib", type=float)
            a.add_argument("--solver-visits", type=int)
            a.add_argument("--solver-fragments", type=int)
        if op == "query":
            for k in NAMES:
                a.add_argument("--" + k.replace("_", "-"), type=float)
            a.add_argument("--stability", action="store_true")
        if op == "growth":
            a.add_argument("--limits", type=int, nargs="+")
        if op == "stability":
            a.add_argument("--compact", action="store_true")
        if op == "audit":
            a.add_argument(
                "--config",
                type=Path,
                help="load this trusted model configuration to execute the plan",
            )
            a.add_argument("--max-seconds", type=float)
            a.add_argument("--max-probes", type=int)
        if op in ("build", "stability", "search"):
            a.add_argument("--record-heads", action="store_true")
            a.add_argument(
                "--resume-if-exists",
                action="store_true",
                help="continue a matching checkpoint or start a fresh run if absent",
            )
        if op == "replay":
            a.add_argument(
                "--domain", type=Path, help="read only the [domain] section of a TOML file"
            )
            a.add_argument("--anchor", type=float, nargs=3)
            a.add_argument("--max-regions", type=int, default=2000000)
            a.add_argument("--output", type=Path, required=True)
        if op == "resume":
            a.add_argument(
                "--resume-order", choices=["dfs", "volume", "prefix_order", "progressive"]
            )
        if op == "window":
            a.add_argument("--output", type=Path, required=True)
            a.add_argument("--anchor", type=float, nargs=3)
            a.add_argument("--shape", choices=["radius", "points", "numeric"], default="radius")
            a.add_argument("--max-seconds", type=float)
        if op == "snapshot":
            a.add_argument("--output", type=Path, required=True)
            a.add_argument("--limit", type=int)
            a.add_argument("--model", type=Path)
            a.add_argument(
                "--partial",
                action="store_true",
                help="export all completed full-length answers without loading a tokenizer",
            )
        if op == "compare":
            a.add_argument("other", type=Path)
            a.add_argument("--cross-profile", action="store_true")
            a.add_argument("--field", choices=["token", "final_text", "verdict"], default="token")
            a.add_argument(
                "--numeric", action="store_true", help="report exact fractions of numeric volume"
            )
        if op in ("export", "view"):
            a.add_argument("--output", type=Path)
            a.add_argument(
                "--include", type=Path, nargs="+", help="additional maps for the offline collection"
            )
            a.add_argument("--format", choices=["html"], default="html")
    return p


def main():
    args = parser().parse_args()
    try:
        out = dispatch(args)
        print(json.dumps(out, ensure_ascii=True, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001 - command boundary returns structured errors
        print(json.dumps({"error": type(e).__name__, "message": str(e)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
