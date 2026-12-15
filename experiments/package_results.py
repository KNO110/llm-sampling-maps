"""Package a local research gallery with its source and comparison receipts."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.storage import require

ROOT = Path(__file__).resolve().parents[1]
NOTICE = """LLM Sampling Maps | Private research collection

Extract the archive before opening a page. Start with out/collections/results.html
for timing comparisons and out/collections/00-research.html for the full selection.
The map viewer and data are embedded. No network or model download is needed.
Move each HTML file on its own for individual viewing, or preserve the directory
layout to retain the links from the summary to paired maps and receipts.

The private collection includes generated text and test outcomes. Review the
rights to each dataset, model and output before distribution. The project
license covers its own code. This collection is separate from the public-safe
viewer preview. Model weights and unfinished working databases are excluded.
"""


def build(root, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    gallery = root / "out/collections"
    expected = ("results.html", "00-research.html", "16-throughput.html")
    require(
        all((gallery / p).is_file() for p in expected), "generate the research collection first"
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip()
    snapshot = subprocess.check_output(["git", "archive", "--format=zip", revision], cwd=root)
    manifest = {}
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:

            def put(name, data):
                require(name not in manifest and ".." not in Path(name).parts, "invalid member")
                manifest[name] = hashlib.sha256(data).hexdigest()
                z.writestr(name, data)

            put("START.txt", (NOTICE + "\nSource revision " + revision + "\n").encode())
            with zipfile.ZipFile(io.BytesIO(snapshot)) as source:
                for f in source.infolist():
                    if f.is_dir():
                        continue
                    require(
                        f.filename.split("/")[0] not in ("runs", "models", ".local", "out"),
                        "private content in source snapshot",
                    )
                    put(f.filename, source.read(f))
            for path in sorted(gallery.glob("*.html")):
                require(not path.is_symlink() and path.is_file(), "unexpected gallery entry")
                put("out/collections/" + path.name, path.read_bytes())
            for path in sorted((root / "runs/graded/speed").glob("*.lsmap")):
                require(not path.is_symlink(), "unexpected map link")
                m = SamplingMap.open(path)
                if m.metadata.get("mode") == "fast":
                    require(
                        m.metadata.get("measurement", {}).get("ordered_tree"),
                        "unverified accelerated map in gallery",
                    )
                put("reviewed-maps/" + path.name, path.read_bytes())
            z.writestr("CONTENTS.sha256.json", json.dumps(manifest, indent=2, sort_keys=True))
        with zipfile.ZipFile(temp) as archive:
            require(len(archive.infolist()) == len(manifest) + 1, "wrong entry count")
            require(
                manifest == json.loads(archive.read("CONTENTS.sha256.json")), "manifest changed"
            )
            for name, digest in manifest.items():
                require(
                    hashlib.sha256(archive.read(name)).hexdigest() == digest, "archive checksum"
                )
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return {
        "revision": revision,
        "members": len(manifest),
        "bytes": dest.stat().st_size,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "out/llm-sampling-maps-private.zip")
    args = p.parse_args()
    require(args.out.suffix == ".zip", "choose a ZIP output")
    print(json.dumps(build(ROOT, args.out)))
