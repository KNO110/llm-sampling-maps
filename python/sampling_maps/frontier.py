"""Represent unfinished histories relative to the resolved token sequences."""

from __future__ import annotations

from bisect import bisect_left

from .analysis import divergence
from .storage import require


def encode(answers, groups):
    """For each pending prefix keep one maximum-LCP answer and the common length."""
    if not answers:
        return []
    order = sorted((tuple(a["ids"]), j) for j, a in enumerate(answers, 1))
    runs = []
    for first, last, prefix in groups:
        pos = bisect_left(order, (prefix, 0))
        length = -1
        for seq, label in order[max(0, pos - 1) : pos + 1]:
            n = divergence(prefix, seq)
            require(n is not None and n < min(len(prefix), len(seq)), "invalid overlapping prefix")
            if n > length:
                index = label
                length = n
        if runs and runs[-1][1] == first and runs[-1][2:] == [index, length]:
            runs[-1][1] = last
        else:
            runs.append([first, last, index, length])
    return runs


def validate(answers, regions, runs):
    require(
        isinstance(runs, list) and runs and len(runs) <= len(regions), "invalid prefix evidence"
    )
    covered = end = 0
    for part in runs:
        require(
            isinstance(part, list) and len(part) == 4 and all(type(v) is int for v in part),
            "invalid prefix descriptor",
        )
        start, stop, label, length = part
        require(
            end <= start < stop <= len(regions)
            and 1 <= label <= len(answers)
            and 0 <= length < len(answers[label - 1]["ids"]),
            "invalid prefix reference",
        )
        require(
            all(regions[i][6] == 0 for i in range(start, stop)), "prefix overlaps a known answer"
        )
        end = stop
        covered += stop - start
    require(covered == sum(r[-1] == 0 for r in regions), "missing prefix evidence")
