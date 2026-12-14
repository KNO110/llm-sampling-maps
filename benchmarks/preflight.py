"""Verify local inputs and the numerical environment before a series starts."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
from pathlib import Path

import psutil
from sampling_maps import Domain, LlamaCpp, MapBuilder, Synthetic, _core
from sampling_maps.backends import file_hash
from sampling_maps.llama import model_identity
from sampling_maps.resources import memory
from sampling_maps.storage import require

ROOT = Path(__file__).resolve().parent


def inputs(root, group, names):
    spec = json.loads((ROOT / (group + ".json")).read_text())
    out = {}
    for name in names:
        require(name in spec, "unregistered input")
        r = spec[name]
        require(r.get("status") != "historical", "historical input excluded")
        if "shards" in r:
            _, ids = model_identity(root / name)
            require(
                ids["shard_sha256"] == [s["sha"] for s in r["shards"]]
                and ids["model_sha256"] == r["sha"],
                "split model digest differs",
            )
            out[name] = {**ids, "size": r["size"], "license": r["license"]}
            continue
        suffix = ".gguf" if group == "models" else Path(r["file"]).suffix
        p = root / (name + suffix)
        if "size" in r:
            require(p.stat().st_size == r["size"], "unexpected file length")
        observed = file_hash(p)
        require(observed == r.get("sha", r.get("sha256")), f"digest differs for {name}")
        out[name] = {"size": p.stat().st_size, "sha256": observed, "license": r["license"]}
    return out


def check(args):
    if args.cpu and args.probe:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    out = {"python": sys.version.split()[0], "packages": {}}
    for package in (
        "llm-sampling-maps",
        "zstandard",
        "psutil",
        "jinja2",
        "pyarrow",
        "scipy",
        "numpy",
    ):
        try:
            out["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out["packages"][package] = None
    _core.validate()
    out["core"] = file_hash(_core.__file__)
    out["rng"] = _core.native_profile()
    require(Domain().count == 21888188677861623013050, "invalid domain cardinality")
    d = Domain([0, 0.5, 1, 1.5, 4], [0.9, 0.95, 1], [0, 0.05, 0.1])
    demo = MapBuilder(Synthetic(4), d).build("Test")
    require(demo.complete and demo.verify(), "core probe failed")
    out["smoke_points"] = str(d.count)
    out["models"] = inputs(args.models, "models", args.model)
    out["datasets"] = inputs(args.datasets, "datasets", args.dataset)
    if args.dataset:
        require(out["packages"]["pyarrow"], "install the studies extra")
    disk = shutil.disk_usage(args.disk).free
    require(disk >= args.reserve_mib * (1 << 20), "insufficient disk reserve")
    out["storage_free"] = disk
    out["ram_available"] = psutil.virtual_memory().available
    if not args.cpu:
        out["device_free_used_total"] = memory(allow_cli=True)
        require(out["device_free_used_total"] is not None, "expected one visible NVIDIA GPU")
    if args.scan:
        out["expf"] = _core.calibrate(False)
        out["logf"] = _core.calibrate(True)
        if args.tail:
            out["expf_tail"] = _core.calibrate_tail()
    if args.probe:
        require(args.model, "choose a registered model for inference")
        answers = {}
        for name in args.model:
            model = LlamaCpp(
                args.models / (name if "shard_sha256" in out["models"][name] else name + ".gguf"),
                gpu_layers=0 if args.cpu else 99,
                context=args.context,
                kv=args.kv,
            )
            prompt = model.render_chat("Give only the integer result of 15 + 23.", thinking=True)
            heads = {}
            run = MapBuilder(model, Domain([0.5, 1, 1.5], [0.9, 0.95, 1], [0, 0.05, 0.1])).build(
                prompt, seed=42, top_k=20, max_tokens=16, record_head=heads.setdefault
            )
            require(run.complete, "incomplete model probe")
            controls = 0
            for point in [(1, 0.95, 0.05), (0.5, 0.9, 0), (1.5, 1, 0.1)]:
                ids, trace = model.reference(prompt, 42, 20, 16, point)
                require(
                    list(ids) == run.lookup(*point)["ids"] and len(ids) == len(trace),
                    "reference tokens differ",
                )
                for i, h in enumerate(trace):
                    require(h.pack() == heads[ids[:i]].pack(), "reference logits differ")
                    controls += 1
            answers[name] = {
                "heads_checked": controls,
                "distinct": len(run.answers),
                "revision": model.id["revision"],
                "backend": run.metadata["stats"]["last_backend"],
            }
            del model
        out["probes"] = answers
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--datasets", type=Path, default=Path("datasets"))
    p.add_argument("--model", nargs="*", default=[])
    p.add_argument("--dataset", nargs="*", default=[])
    p.add_argument(
        "--cpu", action="store_true", help="skip GPU requirement and use CPU for optional probes"
    )
    p.add_argument("--scan", action="store_true")
    p.add_argument("--tail", action="store_true")
    p.add_argument(
        "--probe",
        action="store_true",
        help="load each selected GGUF and perform a checked thinking-template smoke test",
    )
    p.add_argument("--context", type=int, default=18432)
    p.add_argument("--kv", default="q4_0", choices=["q4_0", "q8_0", "f16"])
    p.add_argument("--disk", type=Path, default=Path("."))
    p.add_argument("--reserve-mib", type=int, default=1024)
    a = p.parse_args()
    require(a.reserve_mib >= 0, "invalid reserve")
    if a.tail:
        a.scan = True
    print(json.dumps(check(a), indent=2))
