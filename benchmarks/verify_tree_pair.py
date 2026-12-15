"""Offline, independent lockstep DFS of two complete on-disk prefix trees.

No inference library or model is needed. The online measurement joins the
candidate to its parent by SQL lookup. Here each tree is read independently,
sorted by token ID, then compared record-for-record including terminal edges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import struct
from contextlib import closing
from itertools import pairwise, zip_longest
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.snapshot import checkpoint_map
from sampling_maps.storage import require


def walk(folder):
    db = (folder / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    children = []
    with closing(sqlite3.connect(db, uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        for i, parent, token in conn.execute("SELECT id,parent,token FROM nodes ORDER BY id"):
            require(i == len(children), "gap in node IDs")
            children.append([])
            if i:
                require(0 <= parent < i and token >= 0, "invalid edge")
                children[parent].append((token, i))
            else:
                require(parent == token == -1, "invalid root")
        stack = [(0, -1, 0)]
        while stack:
            depth, token, node = stack.pop()
            edges = children[node]
            edges.sort(reverse=True)
            require(all(x[0] != y[0] for x, y in pairwise(edges)), "duplicate edge")
            if edges:
                pair = conn.execute(
                    "SELECT payload,digest FROM heads WHERE id=?", (node,)
                ).fetchone()
                require(pair is not None, "missing prefix payload")
                payload, checksum = pair
                require(
                    hashlib.sha256(struct.pack("<Q", node) + payload).digest() == checksum,
                    "score checksum",
                )
            else:
                payload = b""
            yield depth, token, payload
            stack.extend((depth + 1, t, i) for t, i in edges)


def pair(reference, trial):
    base, other = [SamplingMap.open(d / "run.lsmap") for d in (reference, trial)]
    require(
        base.complete and other.complete and base.metadata["mode"] == "strict",
        "expected complete trees with a singleton reference",
    )
    for field in ("prompt_sha256", "seed", "max_tokens", "top_k", "draws_sha256"):
        require(base.metadata[field] == other.metadata[field], "input mismatch")
    for field in (
        "prompt_token_sha256",
        "model_sha256",
        "revision",
        "kv",
        "context",
        "gpu_layers",
        "threads",
    ):
        require(
            base.metadata["profile"].get(field) == other.metadata["profile"].get(field),
            "different numerical target",
        )
    require(base.domain.spec() == other.domain.spec(), "different axes")
    for d, stored in ((reference, base), (trial, other)):
        tree = d / "run.lsmwork"
        manifest = CheckpointStore.read_manifest(tree)
        require(manifest["record_heads"], "no recorded heads")
        # Full-length snapshots consume stored terminal answers directly. Do
        # not derive a shorter prefix map from an experimental configuration.
        restored = checkpoint_map(tree, partial=True)
        require(
            restored.complete
            and restored.compare(stored, allow_different_profiles=True)["same"]
            == str(stored.domain.count),
            "checkpoint and map differ",
        )
    labels = base.compare(other, allow_different_profiles=True)
    require(
        labels["same"] == str(base.domain.count) and labels["verdict_different"] == "0",
        "different terminal labels",
    )
    n = leaves = 0
    digest = hashlib.sha256()
    left = walk(reference / "run.lsmwork")
    right = walk(trial / "run.lsmwork")
    with closing(left), closing(right):
        for a, b in zip_longest(left, right):
            require(
                a == b and a is not None,
                "first differing edge or payload after " + str(n) + " prefixes",
            )
            depth, token, head = a
            digest.update(struct.pack("<IiI", depth, token, len(head)))
            digest.update(head)
            if head:
                n += 1
            else:
                leaves += 1
    require(n == base.metadata["stats"]["nodes"] == other.metadata["stats"]["nodes"], "tree size")
    require(leaves == len(base.answers) == len(other.answers), "wrong leaf count")
    return {
        "reference": file_hash(reference / "run.lsmap"),
        "trial": file_hash(trial / "run.lsmap"),
        "prefixes": n,
        "leaves": leaves,
        "points": labels["same"],
        "ordered_tree": digest.hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("trial", type=Path)
    a = p.parse_args()
    print(json.dumps(pair(a.reference, a.trial), indent=2))
