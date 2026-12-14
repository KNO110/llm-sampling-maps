"""Fetch one or more pinned public artifacts into a local cache with SHA-256 verification."""

import argparse
import hashlib
import json
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(kind, keys, output):
    table = json.loads((ROOT / (kind + ".json")).read_text())
    output.mkdir(exist_ok=True, parents=True)
    for key in keys:
        v = table[key]
        is_model = kind == "models"
        filename = v["name"] if is_model else v["file"]
        revision = v["rev"] if is_model else v["revision"]
        expected = v["sha"] if is_model else v["sha256"]
        prefix = "" if is_model else "datasets/"
        path = output / (key + (".gguf" if is_model else ".parquet"))
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"{path} exists with different contents")
            print("verified", path)
            continue
        url = f"https://huggingface.co/{prefix}{v['repo']}/resolve/{revision}/{urllib.parse.quote(filename)}"
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as f:
            tmp = Path(f.name)
            try:
                with urllib.request.urlopen(url, timeout=90) as stream:
                    for part in iter(lambda: stream.read(4 << 20), b""):
                        f.write(part)
            except BaseException:
                f.close()
                tmp.unlink(missing_ok=True)
                raise
        try:
            if digest(tmp) != expected:
                raise ValueError(f"{filename} digest does not match the manifest")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        print("saved", key, v["repo"], v["license"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["models", "datasets"])
    p.add_argument("keys", nargs="+")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    fetch(args.kind, args.keys, args.out or Path(args.kind))
