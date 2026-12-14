"""Recover exact prefix-tree sizes for every requested shorter token budget."""

from __future__ import annotations

from collections import Counter

from .analysis import divergence
from .storage import require


def growth(m, limits=None):
    """Count nodes and outputs from adjacent common-prefix lengths.

    Requires a complete partition. All depths use the original prefix oracle
    and a smaller output cap, not another engine context or sampling policy.
    """
    require(m.complete, "use a complete window or checkpoint snapshot for growth analysis")
    maximum = m.metadata.get("max_tokens") or max(len(a["ids"]) for a in m.answers)
    if limits is None:
        limits = [2**i for i in range(4, maximum.bit_length()) if 2**i < maximum] + [maximum]
    require(all(type(d) is int and 0 < d <= maximum for d in limits), "invalid growth depth")
    events = Counter()
    distinct = Counter()
    eog = Counter()
    previous = None
    for label, a in sorted(enumerate(m.answers, 1), key=lambda p: p[1]["ids"]):
        ids = a["ids"]
        n = len(ids)
        require(n <= maximum, "answer exceeds reported generation limit")
        if previous is None:
            start = 0
        else:
            common = divergence(previous, ids)
            require(
                common is not None and common < min(n, len(previous)),
                "terminal sequences are not prefix-free",
            )
            start = common + 1
        distinct[max(1, start)] += 1
        events[start] += 1
        events[n] -= 1
        if a["stop"] == "eog":
            eog[n] += m.counts[label]
        previous = ids
    requested = sorted(set(limits))
    if not requested:
        return []
    out = []
    live = nodes = answers = stopped = 0
    prev = 0
    for d in sorted(set(events) | set(distinct) | set(eog) | set(requested)):
        if d > requested[-1]:
            break
        nodes += live * (d - prev)
        live += events[d]
        stopped += eog[d]
        answers += distinct[d]
        if d in requested:
            out.append(
                {
                    "limit": d,
                    "answers": answers,
                    "prefixes": nodes,
                    "continuing": live,
                    "eog_points": str(stopped),
                    "limit_points": str(m.domain.count - stopped),
                }
            )
        prev = d
    return out
