"""Package available local, reviewed studies as a set of offline viewer files.

These are private exports. The public examples have a separate reviewed
catalog and packaging command. Missing studies are omitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sampling_maps.cli import html as export


def collection(out, name, paths, groups=None):
    paths = list(paths)
    if not paths:
        return
    unique = {p.name for p in paths}
    if len(unique) != len(paths):
        raise ValueError(f"duplicate filenames in {name}")
    target = out / (name + ".html")
    export(paths[0], target, paths[1:])
    if groups is not None:
        groups[name] = paths
    print(name, len(paths), target.stat().st_size, flush=True)


def graded(root):
    for p in sorted(
        root.glob("*.lsmap"), key=lambda f: (not f.name.startswith("qwen4_35b-"), f.name)
    ):
        if p.name.startswith(("qwen17-", "qwen30moe-")):
            continue
        if p.stem.endswith(("-window", "-points", "-numeric", "-radius")):
            continue
        yield p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("out/collections"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    groups = {}
    root = args.runs / "verified" / "runs"
    pairs = [Path("examples/ratio-71.lsmap"), Path("examples/ratio-42.lsmap")]
    collection(args.out, "01-examples", pairs, groups)
    for folder, label in [
        ("dev", "02-models"),
        ("quantdev", "03-weights"),
        ("held", "04-arithmetic"),
    ]:
        sources = []
        for path in sorted((root / folder).glob("*.lsmap")):
            if path.name.startswith(("qwen17-", "qwen30moe-")):
                continue
            replacement = root / "recovercheck" / path.name
            sources.append(replacement if replacement.exists() else path)
        collection(args.out, label, sources, groups)
    paths = []
    for f in sorted((root / "ext").glob("*.lsmap")):
        graded_path = args.runs / "grades" / f.name
        if graded_path.is_file():
            paths.append(graded_path)
        elif f.name == "uk-2.lsmap":
            paths.append(root / "extra" / "uk-resumed.lsmap")
        else:
            paths.append(f)
    paths.extend(sorted((root / "extra").glob("math-*.lsmap")))
    collection(args.out, "05-external", paths, groups)
    for folder, label in [
        ("thermal", "06-thinking-local"),
        ("longgrid", "07-thinking-grid"),
        ("plaingrid", "08-plain-grid"),
        ("wide", "09-progressive"),
        ("maxlength", "10-extended"),
        ("arch", "11-architectures"),
        ("holdout", "12-code-holdout"),
        ("q4holdout", "12-qwen4-code"),
        ("live", "13-live-search"),
        ("temperatures", "14-temperatures"),
        ("replayplain", "15-projected"),
        ("speed", "16-throughput"),
    ]:
        if (
            folder == "wide"
            and (args.runs / "graded" / "wide-certified" / "nanbeige-he129.lsmap").is_file()
        ):
            folder = "wide-certified"
        collection(args.out, label, graded(args.runs / "graded" / folder), groups)
    windows = sorted((args.runs / "graded" / "wide").glob("*-numeric.lsmap"))
    collection(args.out, "09-complete-windows", windows, groups)
    flagship = args.runs / "graded" / "arch" / "qwen4_35b-he129.lsmap"
    if flagship.exists():
        export(flagship, args.out / "qwen4-he129.html")
    trials = args.runs / "graded" / "speed"
    for task, file, name, reference, candidates in [
        ("nan-he76", "he76-boundary", "HumanEval 76", "ref76", ["fast76a"]),
        (
            "q4-he154",
            "qwen4-he154",
            "Qwen4 · HumanEval 154",
            "refq154",
            ["faster6q154", "sixq154", "rankq154", "slots6q154"],
        ),
        ("q4-he76", "qwen4-he76", "Qwen4 · HumanEval 76", "refq76", ["triq76", "hostq76"]),
        (
            "q4-grid76",
            "qwen4-grid76",
            "Qwen4 · HumanEval 76 grid",
            "q4grid76",
            ["shaped76", "pool12q76"],
        ),
        (
            "q4-grid129",
            "qwen4-grid129",
            "Qwen4 · HumanEval 129",
            "q4gridref",
            ["shaped129", "fusion15q129", "channelq129", "pool15q129", "gridhost129"],
        ),
        (
            "nan-he115",
            "he115",
            "Nanbeige · HumanEval 115",
            "ref115a",
            ["api115", "resize115", "fast115d", "fast115c"],
        ),
        (
            "nan-box38",
            "nanbeige-box38",
            "Nanbeige · HumanEval 38",
            "refbox38",
            ["dense72", "deferred38", "fastbox38"],
        ),
        (
            "q4-box76",
            "qwen4-box76",
            "Qwen4 · HumanEval 76 box",
            "refbox76",
            ["pickervec", "pickerboth", "fourbox76"],
        ),
        ("q4-fan76", "qwen4-fan76", "Qwen4 · HumanEval 76 spread", "reffan76", ["fastfan76"]),
        ("q4-fan129", "qwen4-fan129", "Qwen4 · HumanEval 129 spread", "reffan129", ["fastfan129"]),
        (
            "nan-fan38",
            "nanbeige-fan38",
            "Nanbeige · HumanEval 38 spread",
            "reffan38",
            ["fastfan38"],
        ),
        (
            "nan-ledger",
            "ledger",
            "Ledger · 16,384 tokens",
            "refledger",
            ["optledger", "fastledger"],
        ),
        ("nan-ledger2048", "ledger2048", "Ledger · 2,048 tokens", "ref2048", ["speed2048"]),
        (
            "nan-ledger4096",
            "ledger4096",
            "Ledger · 4,096 tokens",
            "ref4096",
            ["shared4096", "speed4096"],
        ),
    ]:
        original = trials / f"{task}-strict-{reference}.lsmap"
        variants = [trials / f"{task}-fast-{key}.lsmap" for key in candidates]
        selected = [f for f in variants if f.is_file()]
        if original.is_file() and selected:
            export(
                selected[0],
                args.out / (file + ".html"),
                [original, *selected[1:]],
                display_names=[f"{name} · {selected[0].stem.split('-')[-1]}", f"{name} · Singleton"]
                + [f"{name} · {v.stem.split('-')[-1]}" for v in selected[1:]],
            )
    library(args.out, groups)
    history = [
        p
        for d in ("thermal", "longgrid")
        for p in (args.runs / "graded" / d).glob("qwen17-*.lsmap")
        if "-window" not in p.stem
    ]
    archive = args.out / "archive"
    archive.mkdir(exist_ok=True)
    collection(archive, "weights", sorted((root / "quantdev").glob("qwen17-*.lsmap")))
    collection(
        archive, "retired-moe", sorted((args.runs / "graded" / "arch").glob("qwen30moe-*.lsmap"))
    )
    for folder in ("thermal", "longgrid"):
        collection(archive, folder, (p for p in history if p.parent.name == folder))


def library(out, groups):
    studies = {
        "09-progressive": "Joint change",
        "09-complete-windows": "Complete window",
        "13-live-search": "Verdict search",
        "16-throughput": "Throughput trials",
        "12-code-holdout": "Nanbeige programming",
        "12-qwen4-code": "Qwen4 programming",
        "07-thinking-grid": "Thinking grids",
        "08-plain-grid": "Standard grids",
        "10-extended": "Extended context",
        "11-architectures": "Architectures",
        "06-thinking-local": "Local domains",
        "14-temperatures": "Temperature extension",
        "15-projected": "Offline expansion",
        "01-examples": "Examples",
        "02-models": "Model comparison",
        "03-weights": "Weight formats",
        "04-arithmetic": "Arithmetic",
        "05-external": "External tasks",
    }
    files = []
    names = []
    for k, title in studies.items():
        for path in groups.get(k, []):
            files.append(path)
            names.append(title + " · " + path.name)
    if not files:
        return
    require_unique = len(set(names)) == len(files)
    if not require_unique:
        raise ValueError("ambiguous study labels")
    target = out / "00-research.html"
    export(files[0], target, files[1:], display_names=names)
    print("Combined research library", len(files), target.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
