"""Use the measured Qwen4 tile choices for a small subset of tensor shapes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from apply import PARENT, REV, replace


def patch(tree: Path):
    profile = json.loads((tree / ".lsm-tree.json").read_text())
    if profile["revision"] != REV or not profile.get("independent_gate"):
        raise ValueError("the independent gate profile is required")
    key = PARENT + "lsm_rows.cuh"
    text = (tree / key).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != profile["files"][key]:
        raise ValueError("unexpected projection source")
    marker = "    if (!pack && (flags & 32768)) {"
    text = replace(
        text,
        marker,
        """    if (!pack && (flags & 134217728)) {
        // The small Q8_0 matrices need more independent blocks. Use two
        // columns for the long 260-row reduction and four for wider outputs.
        if (T==GGML_TYPE_Q8_0 && inner==8192 && rows==260 && cols>=3)
            pack=cols<=16 ? 2 : 4;
        if (T==GGML_TYPE_Q8_0 && inner==2048 && (rows==64 || rows==512) && cols>2)
            pack=cols<=6 ? 2 : 4;
        if (T==GGML_TYPE_Q8_0 && inner==512 && rows==2048 && cols>=8)
            pack=4;
        if (cols>16 && cols<=24 && T==GGML_TYPE_Q6_K && inner==2048 && rows==248320)
            pack=12;
    }
"""
        + marker,
    )
    marker = "        if (((flags & 8192) || wider) && rows % 4 == 0) {"
    text = replace(
        text,
        marker,
        """        const bool q4_wide=(flags & 134217728) &&
            ((T==GGML_TYPE_Q6_K && inner==256 && rows==8192) ||
             (T==GGML_TYPE_Q5_K && inner==2048 && rows==12288));
        if (((flags & 8192) || wider || q4_wide) && rows % 4 == 0) {""",
    )
    (tree / key).write_text(text)
    profile["files"][key] = hashlib.sha256(text.encode()).hexdigest()
    profile["qwen4_tiles"] = True
    (tree / ".lsm-tree.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())
