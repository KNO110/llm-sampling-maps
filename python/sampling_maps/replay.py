"""Repartition recorded ordered heads on another domain without model inference."""

from __future__ import annotations

import sqlite3
import time
from array import array
from contextlib import contextmanager
from pathlib import Path

from . import _core
from .backends import Head, ModelBackend, file_hash
from .checkpoint import CheckpointStore, checksum, head_checksum
from .domain import Domain, merge_boxes
from .map import SamplingMap
from .storage import canonical, parse, require, sha


@contextmanager
def archive(path):
    manifest = CheckpointStore.read_manifest(path)
    require(manifest.get("record_heads") is True, "checkpoint does not contain recorded heads")
    require(manifest["identity"]["mode"] == "strict", "only strict heads can be replayed")
    db = (Path(path) / "tree.sqlite3").resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(db, uri=True, isolation_level=None)
    try:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN")
        row = conn.execute("SELECT data,digest FROM state WHERE id=1").fetchone()
        require(row and sha(row[0]) == row[1], "damaged checkpoint state")
        record = parse(row[0])
        require(record["manifest"] == sha(canonical(manifest)), "damaged checkpoint manifest")
        yield manifest, record, conn
    finally:
        conn.close()


def validate_head(i, payload, digest, width):
    require(
        payload and len(payload) == width * 8 and head_checksum(i, payload) == digest,
        "damaged or missing recorded head",
    )
    return Head.unpack(payload)


class ReusedHeads(ModelBackend):
    """Look up exact prefixes in a strict checkpoint and infer only missing heads.

    The saved archive is read-only. CPU lookup keeps one path of source node IDs,
    indexed by depth. An uncached request after a hit restores the actual KV path
    with a full-prefix backend call. Skipping a head never advances KV state.
    """

    def __init__(self, base, checkpoint):
        require(
            not getattr(base, "experimental", False)
            and (base.batch_capacity == 1 or getattr(base, "batch_invariant", False)),
            "reuse requires a strict prefix oracle",
        )
        self.base = base
        self.rng = base.rng
        self.source = checkpoint
        self.db = None

    def __enter__(self):
        require(self.db is None, "checkpoint is already open")
        self.view = archive(self.source)
        self.manifest, self.record, self.db = self.view.__enter__()
        self.width = None
        return self

    def __exit__(self, *exc):
        self.db = None
        return self.view.__exit__(*exc)

    def prepare(self, prompt, top_k, max_tokens):
        require(self.db is not None, "open ReusedHeads as a context manager")
        self.width = None
        saved = self.manifest["identity"]
        require(
            sha(prompt.encode()) == saved["prompt_sha256"] and top_k == saved["top_k"],
            "different prompt or top-k",
        )
        profile = self.base.prepare(prompt, top_k, max_tokens)
        require(canonical(profile) == canonical(saved["profile"]), "different prefix oracle")
        require(
            max_tokens == saved["max_tokens"] or getattr(self.base, "length_invariant", False),
            "length invariance not declared",
        )
        self.width = top_k
        self.ids = []
        self.tokens = []
        self.was_hit = False
        self.hits = self.misses = 0
        return profile

    def _edge(self, parent, token, depth):
        if parent is None:
            return None
        row = self.db.execute(
            "SELECT id,depth,regions,answer,digest FROM nodes WHERE parent=? AND token=?",
            (parent, token),
        ).fetchone()
        if row is None:
            require(depth != 0, "missing source root")
            return None
        i, n, areas, label, digest = row
        require(
            depth == n and parent < i and checksum(i, parent, token, n, areas, label) == digest,
            "damaged source edge",
        )
        return None if areas else i

    def _lookup(self, incremental):
        i = self.ids[-1]
        if i is not None:
            data = self.db.execute("SELECT payload,digest FROM heads WHERE id=?", (i,)).fetchone()
            require(data is not None, "missing source head")
            h = validate_head(i, *data, self.width)
            self.hits += 1
            self.was_hit = True
            return h
        self.misses += 1
        if incremental and not self.was_hit and hasattr(self.base, "advance"):
            return self.base.advance(self.tokens[-1], len(self.tokens))
        h = self.base.head(tuple(self.tokens))
        self.was_hit = False
        return h

    def head(self, prefix):
        require(self.db is not None and self.width is not None, "prepare the archive first")
        if not self.ids:
            self.ids.append(self._edge(-1, -1, 0))
        common = 0
        for a, b in zip(prefix, self.tokens):
            if a != b:
                break
            common += 1
        del self.tokens[common:]
        del self.ids[common + 1 :]
        for token in prefix[common:]:
            self.tokens.append(token)
            self.ids.append(self._edge(self.ids[-1], token, len(self.tokens)))
        return self._lookup(False)

    def advance(self, token, depth):
        require(
            self.db is not None
            and self.width is not None
            and self.ids
            and depth == len(self.tokens) + 1,
            "invalid incremental prefix",
        )
        self.tokens.append(token)
        self.ids.append(self._edge(self.ids[-1], token, depth))
        return self._lookup(True)

    def decode(self, ids):
        return self.base.decode(ids)

    def eog(self, token):
        return self.base.eog(token)

    def stable_text(self, prefix):
        return self.base.stable_text(prefix)

    def stats(self):
        return {
            **self.base.stats(),
            "source_manifest": self.record["manifest"],
            "reused_heads": self.hits,
            "new_heads": self.misses,
        }


def arithmetic(identity, domain):
    _core.validate()
    require(
        file_hash(_core.__file__) == identity["core_sha256"]
        and _core.native_profile() == identity["native"],
        "numerical profile differs from recording",
    )
    certs = {}
    for name, log, needed in (
        ("expf", False, domain.axes[0].size > 64),
        ("logf", True, domain.axes[2].grid is None and domain.axes[2].size > 65536),
    ):
        if needed or name in identity["certificates"]:
            cert = {k: v for k, v in _core.calibrate(log).items() if k != "seconds"}
            if name in identity["certificates"]:
                require(
                    canonical(cert) == canonical(identity["certificates"][name]),
                    "scalar function profile differs",
                )
            if needed:
                certs[name] = cert
    return certs


def replay(
    checkpoint,
    domain=None,
    *,
    anchor=None,
    max_regions=2000000,
    solver_visits=8000000,
    solver_fragments=1000000,
):
    """Expand a recorded tree onto another domain under the original draw stream.

    A prefix that leaves the recorded tree is unresolved, including at the
    token limit. Only complete recorded answers supply text and grades.
    """
    begin = time.perf_counter()
    require(type(max_regions) is int and max_regions >= 1, "invalid region limit")
    with archive(checkpoint) as (manifest, record, db):
        task = manifest["task"]
        meta = manifest["identity"].copy()
        if domain is None:
            domain = Domain.parse(manifest["domain"])
        if anchor is None:
            try:
                anchor = domain.values(domain.index(*task["anchor"]))
            except ValueError:
                anchor = domain.values(domain.anchor())
        anchor = domain.values(domain.index(*anchor))
        meta["certificates"] = arithmetic(meta, domain)
        draws = _core.draws(task["seed"], task["max_tokens"], meta["rng"])
        require(sha(canonical(draws)) == meta["draws_sha256"], "draw stream changed")
        solver = _core.IntervalSolver(domain.native, solver_visits, solver_fragments)
        # Each child can be looked up by a single (source parent ID, token)
        # pair. Every non-root node occurs after its parent, even for BFS.
        pending = {(-1, -1): [domain.full]}
        unknown, answers, regions, terminal = [], [], [], []
        parents, tokens, depths = array("q"), array("i"), array("I")
        count = 1
        nodes = reads = refused = skipped = limits = 0
        for row in db.execute(
            "SELECT n.*,h.payload,h.digest FROM nodes n LEFT JOIN heads h USING(id) ORDER BY n.id"
        ):
            i, parent, token, depth, areas, label, digest, payload, check = row
            require(
                i == len(parents) and digest == checksum(i, parent, token, depth, areas, label),
                "damaged checkpoint node",
            )
            if i:
                require(
                    0 <= parent < i and depth == depths[parent] + 1 and token >= 0, "invalid edge"
                )
            else:
                require((parent, token, depth) == (-1, -1, 0), "invalid root")
            parents.append(parent)
            tokens.append(token)
            depths.append(depth)
            box = pending.pop((parent, token), None)
            if areas:
                require(payload is None, "unexpected head at leaf")
                if box and label:
                    answer = parse(label)
                    ids = answer["ids"]
                    require(len(ids) == depth, "wrong terminal depth")
                    j = i
                    for y in reversed(ids):
                        require(tokens[j] == y, "terminal path changed")
                        j = parents[j]
                    answers.append(answer)
                    terminal.append(i)
                    regions.extend((*r, len(answers)) for r in box)
                elif box:
                    unknown.append((parent, box))
                continue
            require(not label and depth < len(draws), "invalid internal node")
            head = validate_head(i, payload, check, task["top_k"])
            reads += 1
            if not box:
                skipped += 1
                continue
            try:
                split, _ = solver.split(head.scores, draws[depth], box)
            except _core.BudgetExceeded:
                refused += 1
                unknown.append((parent, box))
                continue
            projected = count - len(box) + sum(map(len, split.values()))
            if projected > max_regions:
                limits += 1
                unknown.append((parent, box))
                continue
            count = projected
            nodes += 1
            for k, boxes in split.items():
                pending[(i, head.ids[k])] = boxes
        require(
            len(parents) == record["last_id"] + 1 and reads == record["stats"]["nodes"],
            "inconsistent tree size",
        )
        unknown.extend((parent, boxes) for (parent, _), boxes in pending.items())
        require(
            sum(len(boxes) for _, boxes in unknown) + len(regions) == count,
            "inconsistent region count",
        )
        if unknown and terminal:
            # Nearest ancestor whose subtree has a recorded terminal on the
            # target domain. Its depth is the maximum common-prefix length.
            representatives = array("I", [0]) * len(parents)
            for label, i in enumerate(terminal, 1):
                while i >= 0 and not representatives[i]:
                    representatives[i] = label
                    i = parents[i]
            nearest = array("I", [0]) * len(parents)
            for i, parent in enumerate(parents):
                nearest[i] = i if representatives[i] else nearest[parent]
            pieces = {}
            for parent, boxes in unknown:
                require(parent >= 0, "unknown root despite resolved answers")
                j = nearest[parent]
                pieces.setdefault((representatives[j], depths[j]), []).extend(boxes)
            runs = []
            for (rep, n), boxes in pieces.items():
                start = len(regions)
                regions.extend((*r, 0) for r in merge_boxes(boxes))
                runs.append([start, len(regions), rep, n])
            meta["frontier_lcp"] = runs
        elif unknown:
            regions.append((*domain.full, 0))
        stats = {
            "nodes": nodes,
            "recorded_heads": reads,
            "off_domain": skipped,
            "model_calls": 0,
            "budget_refusals": refused,
            "region_refusals": limits,
            "regions": len(regions),
            "seconds": time.perf_counter() - begin,
            "reason": "unresolved" if unknown else "complete",
        }
        meta.update(
            goal="replay",
            strategy="replay",
            anchor=anchor,
            stats=stats,
            source_domain=manifest["domain"],
            source_manifest=record["manifest"],
        )
        return SamplingMap(domain, answers, regions, meta)
