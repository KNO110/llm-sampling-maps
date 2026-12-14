"""Assemble the successful model subdirectories for local grading and review."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.storage import require

MODELS = ("qwen4", "qwen8", "qwen4_35b", "qwen35hybrid")


def write(path, records):
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))


def collect(root, destination):
    pinned = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "models.json").read_text()
    )
    anchors = []
    summary = []
    profiles = []
    for alias in MODELS:
        folder = root / alias
        if not (folder / "summary.jsonl").is_file():
            continue
        r = json.loads((folder / "summary.jsonl").read_text())
        ref = json.loads((folder / "anchor.json").read_text())
        profile = json.loads((folder / "profile.json").read_text())
        radius = json.loads((folder / "radius.json").read_text())
        src = folder / (alias + "-he129.lsmap")
        m = SamplingMap.open(src)
        require(profile["model_sha256"] == pinned[alias]["sha"], "unknown weight digest")
        require(
            r["alias"] == ref["alias"] == alias and r["task"] == ref["task"] == "he129",
            "unexpected architecture case",
        )
        require(
            ref["template"] == m.metadata["template_sha256"]
            and ref["prompt_sha"] == m.metadata["prompt_sha256"],
            "wrong prompt",
        )
        require(
            m.metadata["mode"] == "strict"
            and all(m.metadata["profile"][k] == v for k, v in profile.items()),
            "inconsistent profile",
        )
        require(r["short_control"]["points"] == 3, "missing short native controls")
        if (folder / (alias + "-he129.bin")).exists():
            require(
                file_hash(folder / (alias + "-he129.bin")) == ref["trace"], "trace digest changed"
            )
        if r["known_anchor"]:
            require(r["checked_heads"] == ref["tokens"], "incomplete anchor verification")
        dest = root / src.name
        if not dest.exists():
            shutil.copyfile(src, dest)
        require(file_hash(src) == file_hash(dest), "conflicting trial on disk")
        anchors.append(ref)
        summary.append(r)
        record = {
            k: profile[k]
            for k in ("revision", "model_sha256", "context", "kv", "parallel", "adapter", "batch")
        }
        record.update(
            alias=alias,
            nearest=radius["token"]["upper_exact"],
            first=radius["token"]["first_difference"],
            peak=radius["peak"],
            native_checks=r["short_control"]["points"],
            extra=r["extra_checks"],
            map_sha=file_hash(src),
        )
        profiles.append(record)
        print(
            alias,
            r["complete"],
            r["answers"],
            r["nodes"],
            ref["tokens"],
            ref["through_close"],
            r["extra_checks"],
        )
    require(summary, "no successful trials yet")
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "arch-anchors.jsonl", anchors)
    write(destination / "arch-profiles.jsonl", profiles)
    write(root / "summary.jsonl", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("research/data/thinking"))
    args = p.parse_args()
    collect(args.root, args.out)
