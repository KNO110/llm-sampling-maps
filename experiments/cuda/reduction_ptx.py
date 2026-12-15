"""Identify the product rounded before the first V update in the SM89 ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def code(ptx, variant):
    marker = f"Li128ELi3EL9ggml_type2ELS0_2ELb0ELb0ELb0ELb1ELb1ELi{variant}E"
    matches = [
        entry
        for entry in ptx.split(".entry ")
        if marker in entry.partition("(")[0] and "flash_attn_ext_vec" in entry[:60]
    ]
    if len(matches) != 1:
        raise ValueError("the SM89 three-query signature changed")
    return [s.strip() for s in matches[0].splitlines() if s.strip()]


def rescaling(lines):
    barrier = next(i for i, s in enumerate(lines) if s.startswith("bar.warp"))
    update = next(i for i, s in enumerate(lines) if i > barrier and s.startswith("fma.rn.ftz.f32"))
    fields = re.findall(r"%f\d+", lines[update])
    if len(fields) != 4:
        raise ValueError("unexpected PTX update")
    product = next(
        i
        for i in range(update - 1, -1, -1)
        if re.match(r"mul(?:\.rn)?\.ftz\.f32 " + fields[-1] + ",", lines[i])
    )
    return {
        "barrier": barrier,
        "product": product,
        "update": update,
        "rounded_before_barrier": product < barrier,
        "product_ptx": lines[product],
        "update_ptx": lines[update],
    }


def inspect(build):
    paths = list(build.rglob("fattn-vec-instance-q4_0-q4_0.cu.o"))
    if len(paths) != 1:
        raise ValueError("one q4_0 attention object required")
    data = subprocess.check_output(["cuobjdump", "--dump-ptx", str(paths[0])]).decode()
    short, full = [rescaling(code(data, i)) for i in (0, 4)]
    return {
        "object_sha256": hashlib.sha256(paths[0].read_bytes()).hexdigest(),
        "abbreviated": short,
        "full": full,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("build", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(inspect(args.build), indent=2) + "\n")
