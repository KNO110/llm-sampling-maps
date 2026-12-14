"""Package available local, reviewed studies as a set of offline viewer files.

These are private exports. Only the two short ratio examples are intended
for the source distribution. Missing studies are omitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sampling_maps.cli import html as export


def collection(out, name, paths):
    paths = list(paths)
    if not paths:
        return
    unique = {p.name for p in paths}
    if len(unique) != len(paths):
        raise ValueError(f"duplicate filenames in {name}")
    target = out / (name + ".html")
    export(paths[0], target, paths[1:])
    print(name, len(paths), target.stat().st_size, flush=True)


def graded(root):
    for p in sorted(root.glob("*.lsmap")):
        if p.name.startswith("qwen17-"):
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
    root = args.runs / "verified" / "runs"
    pairs = [Path("examples/ratio-71.lsmap"), Path("examples/ratio-42.lsmap")]
    collection(args.out, "01-examples", pairs)
    for folder, label in [
        ("dev", "02-models"),
        ("quantdev", "03-weights"),
        ("held", "04-arithmetic"),
    ]:
        sources = []
        for path in sorted((root / folder).glob("*.lsmap")):
            replacement = root / "recovercheck" / path.name
            sources.append(replacement if replacement.exists() else path)
        collection(args.out, label, sources)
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
    collection(args.out, "05-external", paths)
    for folder, label in [
        ("thermal", "06-thinking-local"),
        ("longgrid", "07-thinking-grid"),
        ("plaingrid", "08-plain-grid"),
        ("wide", "09-progressive"),
        ("maxlength", "10-extended"),
        ("arch", "11-architectures"),
    ]:
        if (
            folder == "wide"
            and (args.runs / "graded" / "wide-certified" / "nanbeige-he129.lsmap").is_file()
        ):
            folder = "wide-certified"
        collection(args.out, label, graded(args.runs / "graded" / folder))
    windows = sorted((args.runs / "graded" / "wide").glob("*-numeric.lsmap"))
    collection(args.out, "09-complete-windows", windows)
    history = [
        p
        for d in ("thermal", "longgrid")
        for p in (args.runs / "graded" / d).glob("qwen17-*.lsmap")
        if "-window" not in p.stem
    ]
    archive = args.out / "archive"
    archive.mkdir(exist_ok=True)
    for folder in ("thermal", "longgrid"):
        collection(archive, folder, (p for p in history if p.parent.name == folder))


if __name__ == "__main__":
    main()
