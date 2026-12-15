"""Package available local, reviewed studies as a set of offline viewer files.

These are private exports. Only the two short ratio examples are intended
for the source distribution. Missing studies are omitted.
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
    original = trials / "nan-he76-strict-ref76.lsmap"
    accelerated = trials / "nan-he76-fast-fast76a.lsmap"
    if original.is_file() and accelerated.is_file():
        export(
            accelerated,
            args.out / "he76-boundary.html",
            [original],
            display_names=["HumanEval 76 · CUDA tree", "HumanEval 76 · Singleton"],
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
