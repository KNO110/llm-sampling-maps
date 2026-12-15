"""Small, model-free reports shared by the terminal and local MCP tools."""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .domain import NAMES, value
from .storage import require


def examples_root():
    installed = Path(__file__).with_name("examples")
    if installed.is_dir():
        return installed
    return Path(__file__).resolve().parents[2] / "examples"


def examples():
    index = examples_root() / "catalog.json"
    if not index.is_file():
        raise FileNotFoundError(
            "Examples missing. Install the current wheel or rebuild the package."
        )
    return json.loads(index.read_text(encoding="utf-8"))


def map_path(name):
    if not str(name).startswith("demo:"):
        return Path(name)
    key = str(name)[5:]
    require(
        key in examples(), f"Unknown example {key!r}. Run lsm examples to list the available names."
    )
    return examples_root() / (key + ".lsmap")


def point_info(m, temperature=None, top_p=None, min_p=None):
    """Report one point without copying a long text or list of token IDs to the client."""
    row = m.lookup(temperature, top_p, min_p)
    result = {k: row[k] for k in ("status", "point", "label")}
    result["point"] = dict(zip(NAMES, row["point"]))
    if row["status"] == "known":
        result.update(
            tokens=len(row["ids"]),
            stop=row["stop"],
            verdict=row.get("verdict"),
            thinking=row.get("thinking_state"),
        )
    return result


def short_changes(report):
    """Only copy the public, bounded fields needed to locate a change."""
    result = {"status": report["status"]}
    for kind in ("token", "verdict", "final_text"):
        change = report.get(kind)
        result[kind] = (
            None
            if not change
            else {
                k: change.get(k)
                for k in (
                    "status",
                    "lower_exact",
                    "upper_exact",
                    "lower",
                    "upper",
                    "point",
                    "first_difference",
                    "label",
                )
            }
        )
    return result


def describe(m, top=5):
    """Keep unknown coverage separate from ungraded answers and from test failures."""
    require(type(top) is int and 0 <= top <= 50, "top must be an integer from 0 to 50")
    measures = m.measures()
    grades = Counter()
    masses = Counter()
    for label, weight in measures.items():
        verdict = m.answers[label - 1].get("verdict") if label else "unknown"
        grade = verdict if verdict in ("pass", "fail", "unknown") else "unrated"
        if label:
            grades[grade] += 1
        masses[grade] += Fraction(weight["numeric_fraction"])
    sizes = [len(a["ids"]) for a in m.answers]
    axis_info = {}
    for key, axis in zip(NAMES, m.domain.axes):
        info = {
            "kind": "grid" if axis.grid else "range",
            "min": value(axis.start),
            "max": value(axis.end),
            "count": axis.size,
        }
        if axis.grid and axis.size <= 32:
            info["values"] = [value(n) for n in axis.grid]
        axis_info[key] = info
    meta = m.metadata
    labels = sorted(
        range(1, len(sizes) + 1),
        key=lambda i: Fraction(measures[i]["numeric_fraction"]),
        reverse=True,
    )
    stats = meta.get("stats") or {}
    return {
        "mode": meta["mode"],
        "seed": meta.get("seed"),
        "top_k": meta.get("top_k"),
        "max_tokens": meta.get("max_tokens"),
        "thinking": meta.get("thinking"),
        "complete": m.complete,
        "points": str(m.domain.count),
        "unknown": str(m.counts[0]),
        "regions": len(m.regions),
        "answers": len(sizes),
        "prefixes": stats.get("nodes"),
        "min_length": min(sizes, default=None),
        "max_length": max(sizes, default=None),
        "at_limit": sum(a["stop"] == "limit" for a in m.answers),
        "verdict_counts": {k: grades[k] for k in ("pass", "fail", "unrated")},
        "numeric_shares": {k: float(masses[k]) for k in ("pass", "fail", "unrated", "unknown")},
        "axes": axis_info,
        "anchor": point_info(m),
        "largest": [
            {
                "label": i,
                "tokens": sizes[i - 1],
                "verdict": m.answers[i - 1].get("verdict"),
                "stop": m.answers[i - 1]["stop"],
                "numeric_share": measures[i]["numeric_share"],
            }
            for i in labels[:top]
        ],
    }
