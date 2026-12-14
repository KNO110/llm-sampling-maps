"""Measure branch parallelism and causal n-gram reuse on complete private maps.

No weights are needed. Never put response text, token IDs or prompts in output.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.storage import require


def walks(sequences):
    # The token-ID order is also available online after each partition.
    # Shared prefixes need to be evaluated once.
    previous = ()
    for seq in sorted(sequences):
        common = next(
            (j for j, (a, b) in enumerate(zip(previous, seq)) if a != b),
            min(len(previous), len(seq)),
        )
        start = common + 1 if previous else 0
        require(not previous or common < min(len(seq), len(previous)), "not prefix free")
        yield seq, start
        previous = seq


def widths(sequences):
    changes = Counter()
    for seq, start in walks(sequences):
        changes[start] += 1
        changes[len(seq)] -= 1
    result = []
    count = 0
    for i in range(max(changes)):
        count += changes[i]
        result.append(count)
    return result


def ngram(sequences, n, draft):
    # Index every already observed n-gram continuation by its most recent
    # location. Do not copy any future continuation from the current path.
    memory = {}
    rounds = drafted = accepted = calls = 0
    for serial, (seq, start) in enumerate(walks(sequences)):
        i = start
        while i < len(seq):
            hit = memory.get(seq[i - n : i]) if i >= n else None
            if hit is None:
                proposal = ()
            else:
                earlier, path, at = hit
                end = i if earlier == serial else len(path)
                proposal = path[at : min(at + draft, end)]
            ok = 0
            for y in proposal:
                if i + ok + 1 >= len(seq) or seq[i + ok] != y:
                    break
                ok += 1
            rounds += 1
            drafted += len(proposal)
            calls += 1 + ok
            accepted += ok
            for j in range(max(n, i), i + ok + 1):
                memory[seq[j - n : j]] = (serial, seq, j)
            i += 1 + ok
    return {"rounds": rounds, "accepted": accepted, "proposed": drafted, "heads": calls}


def summary(path, drafts=True):
    m = SamplingMap.open(path)
    require(m.complete, "cannot estimate a complete traversal on this input")
    sequences = [tuple(a["ids"]) for a in m.answers]
    w = widths(sequences)
    counts = Counter(w)
    heads = sum(w)
    t = m.metadata["stats"]
    require(heads == t["nodes"], "wrong number of prefixes")
    size = [1, 2, 4, 8, 12, 16, 24, 32, 64]
    lower = {str(k): max(len(w), (heads + k - 1) // k) for k in size}
    levels = {str(k): sum((x + k - 1) // k for x in w) for k in size}
    row = {
        "file_sha256": file_hash(path),
        "points": str(m.domain.count),
        "answers": len(sequences),
        "heads": heads,
        "chain": len(w),
        "width_histogram": {str(k): counts[k] for k in sorted(counts)},
        "rounds_lower": lower,
        "level_order": levels,
        "source_s": t["seconds"],
        "forward_s": t["last_backend"]["decode_s"],
        "top_k_s": t["last_backend"]["top_k_s"],
        "split_s": t["split_s"],
    }
    if drafts:
        trials = {f"{n}-{k}": ngram(sequences, n, k) for n, k in [(2, 3), (4, 3), (4, 7), (8, 7)]}
        require(all(v["heads"] == heads for v in trials.values()), "draft skipped active heads")
        row["drafts"] = trials
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs/long"))
    a = p.parse_args()
    pairs = [
        ("nan-window", a.root / "reconstruct/nanbeige-he129.lsmap"),
        ("q4-window", a.root / "q4-decoded/qwen4_35b-he129.lsmap"),
    ]
    pairs.extend(
        (path.stem, path) for path in sorted((a.root / "longgrid").glob("nanbeige-*.lsmap"))
    )
    require(len(pairs) == 8, "missing controls")
    with a.out.open("w") as f:
        for name, path in pairs:
            row = {"name": name, **summary(path)}
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            print(name, row["heads"], row["chain"], row["level_order"]["16"], flush=True)
