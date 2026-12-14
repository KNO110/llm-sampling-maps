"""Fetch one or more pinned public artifacts into a local cache with SHA-256 verification."""

import argparse
import hashlib
import http.client
import json
import tempfile
import time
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


def fetch_ranges(url, path, size, chunk):
    """Resume a verified-revision download at an exact byte offset."""
    tmp = path.with_suffix(path.suffix + ".part")
    offset = tmp.stat().st_size if tmp.exists() else 0
    if offset > size:
        raise ValueError(f"{tmp.name} exceeds the expected length")
    with tmp.open("ab") as f:
        while offset < size:
            end = min(size, offset + chunk)
            for attempt in range(4):
                try:
                    request = urllib.request.Request(
                        url + "?download=true",
                        headers={
                            "Range": f"bytes={offset}-{end - 1}",
                            "Accept-Encoding": "identity",
                        },
                    )
                    with urllib.request.urlopen(request, timeout=60) as response:
                        if (
                            response.status != 206
                            or response.headers.get("Content-Range")
                            != f"bytes {offset}-{end - 1}/{size}"
                        ):
                            raise ValueError("the server did not honor the byte range")
                        data = response.read(end - offset + 1)
                        if len(data) != end - offset:
                            raise OSError("incomplete range")
                    break
                except (OSError, http.client.HTTPException):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            f.write(data)
            f.flush()
            offset = end
            print(f"{path.name} {offset}/{size}", flush=True)
    return tmp


def fetch(kind, keys, output, range_mib=0):
    table = json.loads((ROOT / (kind + ".json")).read_text())
    output.mkdir(exist_ok=True, parents=True)
    for key in keys:
        v = table[key]
        if "shards" in v:
            target = output / key
            target.mkdir(exist_ok=True, parents=True)
            for shard in v["shards"]:
                file = Path(shard["name"]).name
                fetch_one(kind, {**v, **shard}, target / file, range_mib)
        else:
            suffix = ".gguf" if kind == "models" else Path(v["file"]).suffix
            fetch_one(kind, v, output / (key + suffix), range_mib)


def fetch_one(kind, v, path, range_mib):
    output = path.parent
    key = path.stem
    is_model = kind == "models"
    filename = v["name"] if is_model else v["file"]
    revision = v["rev"] if is_model else v["revision"]
    expected = v["sha"] if is_model else v["sha256"]
    prefix = "" if is_model else "datasets/"
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"{path} exists with different contents")
        print("verified", path)
        return
    url = f"https://huggingface.co/{prefix}{v['repo']}/resolve/{revision}/{urllib.parse.quote(filename)}"
    if range_mib and is_model:
        if not 1 <= range_mib <= 128:
            raise ValueError("range size must be 1..128 MiB")
        tmp = fetch_ranges(url, path, v["size"], range_mib << 20)
        if digest(tmp) != expected:
            raise ValueError(f"{tmp.name} does not match the manifest")
        if path.exists():
            raise FileExistsError(path)
        tmp.rename(path)
        return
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
    p.add_argument(
        "--range-mib",
        type=int,
        default=0,
        help="resume large model downloads in verified byte ranges",
    )
    args = p.parse_args()
    fetch(args.kind, args.keys, args.out or Path(args.kind), args.range_mib)
