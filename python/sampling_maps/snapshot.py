"""Recover the complete short-prefix map already contained in a longer traversal."""

from __future__ import annotations

import os
from pathlib import Path

from . import _core
from .backends import Synthetic
from .checkpoint import CheckpointStore
from .domain import Domain, merge_boxes
from .frontier import encode
from .llama import model_identity
from .map import SamplingMap
from .storage import canonical, require, sha


def checkpoint_map(checkpoint, *, limit=None, model=None, partial=False):
    """Project a strict checkpoint onto a shorter common length without inference.

    A pending prefix of length d determines its exact first d tokens. Every
    terminal node also determines each shorter rollout with the same prompt and
    fixed context. Selecting the shallowest pending depth gives full coverage.
    """
    manifest, nodes, stats = CheckpointStore.snapshot(checkpoint)
    identity = manifest["identity"]
    task = manifest["task"]
    d = Domain.parse(manifest["domain"])
    maximum = min(
        (len(node.prefix) for node in nodes if node.answer is None), default=task["max_tokens"]
    )
    if partial:
        require(limit is None, "a full-length partial export cannot take a shorter limit")
        answers = []
        regions = []
        pending = []
        for node in nodes:
            label = 0
            if node.answer:
                answers.append(node.answer)
                label = len(answers)
            elif identity["mode"] == "strict":
                pending.append((len(regions), len(regions) + len(node.regions), node.prefix))
            regions.extend((*b, label) for b in node.regions)
        if pending and answers:
            identity = {**identity, "frontier_lcp": encode(answers, pending)}
        return SamplingMap(
            d,
            answers,
            regions,
            {
                **identity,
                "anchor": task["anchor"],
                "goal": "partial_snapshot",
                "source_nodes": stats["nodes"],
                "max_complete_depth": maximum,
                "stats": stats,
            },
        )
    require(identity["mode"] == "strict", "snapshot requires strict prefix invariance")
    _core.RegionIndex(d.full, [b for node in nodes for b in node.regions])
    if limit is None:
        limit = maximum
    require(
        type(limit) is int and 0 < limit <= maximum,
        f"requested depth is not fully covered (maximum {maximum})",
    )
    profile = identity["profile"]
    if profile["backend"] == "llama.cpp":
        require(model is not None, "specify the trusted GGUF for vocabulary-only decoding")
        if isinstance(model, (str, Path)):
            path, files = model_identity(model)
            require(files["model_sha256"] == profile["model_sha256"], "different tokenizer source")
            libdir = os.getenv("LSM_LLAMA_LIB", "")
            cookie = os.add_dll_directory(libdir) if os.name == "nt" and libdir else None
            try:
                from . import _llama

                require(_llama.revision == profile["revision"], "different engine revision")
                vocab = _llama.Vocabulary(str(path), libdir)
            finally:
                if cookie:
                    cookie.close()

            def decode(ids):
                return vocab.decode(ids).decode("utf8", errors="replace")
        else:
            require(
                model.id["model_sha256"] == profile["model_sha256"]
                and model.id["revision"] == profile["revision"],
                "different tokenizer",
            )
            decode = model.decode
    elif profile["backend"] == "synthetic":
        decode = Synthetic().decode
    else:
        raise ValueError("this backend has no registered length-independent decoder")
    grouped = {}
    for n in nodes:
        ids = n.prefix[:limit]
        reason = n.answer["stop"] if n.answer and len(n.prefix) <= limit else "limit"
        grouped.setdefault((ids, reason), []).extend(n.regions)
    answers = []
    regions = []
    for (ids, reason), areas in grouped.items():
        answers.append({"ids": list(ids), "text": decode(ids), "stop": reason, "verdict": None})
        regions.extend((*b, len(answers)) for b in merge_boxes(areas))
    meta = {
        **identity,
        "max_tokens": limit,
        "anchor": task["anchor"],
        "goal": "snapshot",
        "checker": None,
        "source_limit": task["max_tokens"],
        "source_nodes": stats["nodes"],
        "source_draws_sha256": identity.get("draws_sha256"),
        "max_complete_depth": maximum,
    }
    if _core.native_profile() == identity["native"]:
        draws = _core.draws(identity["seed"], task["max_tokens"], identity["rng"])
        require(sha(canonical(draws)) == identity["draws_sha256"], "RNG profile changed")
        meta["draws_sha256"] = sha(canonical(draws[:limit]))
    else:
        meta.pop("draws_sha256", None)
    return SamplingMap(d, answers, regions, meta)
