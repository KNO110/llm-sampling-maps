"""Redecode a recorded Qwen4 map with vocabulary-only access. No inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sampling_maps import SamplingMap, _llama
from sampling_maps.backends import file_hash
from sampling_maps.llama import model_identity
from sampling_maps.storage import require, sha
from sampling_maps.thinking import completion


def audit(src, model, dest):
    m = SamplingMap.open(src)
    path, digest = model_identity(model)
    require(m.metadata["profile"]["model_sha256"] == digest["model_sha256"], "model changed")
    vocab = _llama.Vocabulary(str(path), "")
    rows = []
    for a in m.answers:
        ids = a["ids"]

        def decode(limit, ids=ids):
            return vocab.decode(ids[:limit]).decode("utf8", errors="replace")

        old = a["text"]
        text = decode(len(ids))
        marker = "</think>"
        require(
            marker not in old and text.count(marker) == 1 and text.replace(marker, "", 1) == old,
            "unexpected decoding change",
        )
        lo, hi = 0, len(ids)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if marker in decode(mid):
                hi = mid
            else:
                lo = mid
        final = completion(text, True, opened=True, finished=a["stop"] == "eog")
        require(final.state == "active" and final.final, "missing final answer")
        rows.append(
            {
                "length": len(ids),
                "through_close": hi,
                "delimiter_id": ids[hi - 1],
                "old_sha256": sha(old.encode()),
                "new_sha256": sha(text.encode()),
                "final_sha256": sha(final.final.encode()),
                "unchanged_except_delimiter": True,
            }
        )
        a["text"] = text
        a["verdict"] = None
    m.metadata["decoder_sha256"] = file_hash(_llama.__file__)
    m.metadata["checker"] = None
    dest.mkdir(exist_ok=True, parents=True)
    m.save(dest / src.name)
    prior = SamplingMap.open(src)
    require(m.compare(prior)["same"] == str(m.domain.count), "token or stop labels changed")
    result = {
        "source": file_hash(src),
        "model": digest,
        "points": str(m.domain.count),
        "old_adapter": m.metadata["profile"]["adapter"],
        "new_adapter": m.metadata["decoder_sha256"],
        "records": rows,
    }
    (dest / "check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "verified", [(r["length"], r["through_close"], r["delimiter_id"]) for r in rows], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    audit(a.src, a.model, a.dest)
