"""Cover every recorded head with a minimal set of reference trajectories."""

from __future__ import annotations

import time

from . import _core
from .backends import Recorded
from .cache import PrefixCache
from .checkpoint import CheckpointStore, head_checksum
from .domain import Domain
from .replay import ReusedHeads, archive
from .storage import canonical, require


def audit_heads(checkpoint, model=None, *, max_seconds=None, max_probes=None, progress=None):
    """Plan a minimal path cover or compare it against fresh single-point runs.

    This checks the ordered heads actually stored at committed prefixes. It does
    not evaluate every terminal sibling or re-prove the sampler arithmetic.
    """
    import math

    require(
        max_seconds is None or math.isfinite(max_seconds) and max_seconds >= 0, "invalid time limit"
    )
    require(
        max_probes is None or type(max_probes) is int and max_probes >= 0, "invalid probe limit"
    )
    started = time.perf_counter()
    manifest, nodes, stats = CheckpointStore.snapshot(checkpoint)
    d = Domain.parse(manifest["domain"])
    _core.RegionIndex(d.full, [b for n in nodes for b in n.regions])
    task = manifest["task"]
    with archive(checkpoint) as (source, record, db):
        require(
            canonical(source) == canonical(manifest)
            and record["stats"]["nodes"] == stats["nodes"]
            and record["last_id"] + 1 == stats["nodes"] + len(nodes),
            "writer advanced during audit setup, retry on a stable checkpoint",
        )
        # A maximal internal node has at least one active child and no
        # expanded child. One root-to-child control covers that entire path.
        maximal = {n.parent: n for n in reversed(nodes) if n.parent >= 0}
        for (parent,) in db.execute("SELECT parent FROM nodes WHERE length(regions)=0"):
            maximal.pop(parent, None)
        targets = [maximal[i] for i in sorted(maximal)]
        size = stats["nodes"]
        require(size > 0 and targets, "no committed heads to check")
        saved = source["identity"]
        if model is not None:
            require(
                not isinstance(model, (ReusedHeads, PrefixCache, Recorded))
                and not getattr(model, "experimental", False)
                and (model.batch_capacity == 1 or getattr(model, "batch_invariant", False)),
                "auditing requires a single-sequence reference provider",
            )
            profile = model.prepare(task["prompt"], task["top_k"], task["max_tokens"])
            require(canonical(profile) == canonical(saved["profile"]), "reference provider changed")
            require(model.rng == saved["rng"], "reference draw generator changed")
            draws = _core.draws(task["seed"], task["max_tokens"], model.rng)
            from .storage import sha

            require(sha(canonical(draws)) == saved["draws_sha256"], "different draw stream")
        seen = bytearray(record["last_id"] + 1)
        verified = observations = 0
        results = []
        checked = 0
        for n in targets:
            if model is None:
                break
            if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                break
            if max_probes is not None and checked >= max_probes:
                break
            box = n.regions[0]
            x = d.values(box[::2])
            length = len(n.prefix)
            limit = length if getattr(model, "length_invariant", False) else task["max_tokens"]
            t = time.perf_counter()
            ids, heads = model.reference(task["prompt"], task["seed"], task["top_k"], limit, x)
            native = time.perf_counter() - t
            require(
                len(ids) == len(heads) and tuple(ids[:length]) == n.prefix,
                f"token mismatch on path to node {n.id}",
            )
            if n.answer:
                require(tuple(n.answer["ids"]) == n.prefix, "terminal IDs differ from tree edges")
                reason = "eog" if model.eog(ids[-1]) else "limit"
                require(
                    len(ids) == length and reason == n.answer["stop"],
                    "different terminal condition",
                )
                require(model.decode(ids) == n.answer["text"], "decoded text changed")
            else:
                require(not model.eog(ids[length - 1]), "EOG at a pending prefix")
            j = n.parent
            for depth in reversed(range(length)):
                row = db.execute(
                    "SELECT n.parent,n.depth,h.payload,h.digest FROM nodes n JOIN heads h USING(id) "
                    "WHERE n.id=?",
                    (j,),
                ).fetchone()
                require(
                    row and row[1] == depth and row[3] == head_checksum(j, row[2]),
                    "damaged audit edge",
                )
                require(row[2] == heads[depth].pack(), f"head mismatch at node {j}, depth {depth}")
                if not seen[j]:
                    verified += 1
                    seen[j] = 1
                observations += 1
                j = row[0]
            require(j == -1, "reference path did not terminate at the root")
            checked += 1
            r = {
                "point": x,
                "prefix_length": length,
                "native_ids": len(ids),
                "native_s": native,
                "new_total": verified,
                "terminal": bool(n.answer),
            }
            results.append(r)
            if progress:
                progress(dict(r))
        if checked == len(targets):
            require(verified == size, "incomplete path cover")
        return {
            "status": "planned" if model is None else "verified" if verified == size else "partial",
            "source_manifest": record["manifest"],
            "source_complete": all(n.answer is not None for n in nodes),
            "heads": size,
            "planned_probes": len(targets),
            "planned_observations": sum(len(n.prefix) for n in targets),
            "checked_probes": checked,
            "verified_heads": verified,
            "observations": observations,
            "probes": results,
            "seconds": time.perf_counter() - started,
        }
