"""Independent checks for the two-coordinate HumanEval 129 witness.

This is a post hoc analysis. No generated source is executed on the inference host.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from sampling_maps import SamplingMap, _core
from sampling_maps.analysis import divergence
from sampling_maps.backends import file_hash

CENTER = (0.6, 0.95, 0.0)
FILE = "nanbeige-he129.lsmap"


def seq_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def export_geometry(root, out):
    """Keep the geometry and answer digests. Omit text, token sequences and scores."""
    m = SamplingMap.open(root / "wide" / FILE)
    window = SamplingMap.open(root / "wide" / "nanbeige-he129-numeric.lsmap")
    if any(a.grid is not None for a in m.domain.axes):
        raise ValueError("this exporter requires all-float axes")
    rows = []
    for r in m.regions:
        if r[-1]:
            rows.append([m.domain.axes[i // 2].start + v for i, v in enumerate(r[:6])] + [r[-1]])
    data = {
        "format": "binary32-bits-lo-inclusive-hi-exclusive",
        "domain": [x for a in m.domain.axes for x in (a.start, a.end + 1)],
        "window": [x for a in window.domain.axes for x in (a.start, a.end + 1)],
        "labels": [
            {
                "id": j,
                "grade": a["verdict"],
                "sequence": seq_hash(a["ids"]),
                "stop": a["stop"],
                "tokens": len(a["ids"]),
            }
            for j, a in enumerate(m.answers, 1)
        ],
        "regions": rows,
    }
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def exact_check(m):
    """Use only the face values in the original coordinates and Python rationals."""
    center = m.domain.values(m.domain.index(*CENTER))
    span = [Fraction(a.native.at(a.size - 1)) - Fraction(a.native.at(0)) for a in m.domain.axes]
    closest = {}
    boxes = Counter()
    for b in m.regions:
        label = b[-1]
        grade = m.answers[label - 1]["verdict"] if label else "unknown"
        boxes[grade] += 1
        if grade == "pass":
            continue
        if grade not in ("unknown", "fail"):
            raise ValueError("unexpected grading state")
        point = tuple(
            min(max(x, a.native.at(b[2 * i])), a.native.at(b[2 * i + 1] - 1))
            for i, (x, a) in enumerate(zip(center, m.domain.axes))
        )
        d = max(abs(Fraction(x) - Fraction(c)) / v for x, c, v in zip(point, center, span))
        if grade not in closest or d < closest[grade][0]:
            closest[grade] = d, point
    if not closest["fail"][0] < closest["unknown"][0]:
        raise ValueError("unresolved region too close")
    return closest, boxes


def points(m):
    near = m.stability(*CENTER)["verdict"]
    found, boxes = exact_check(m)
    gap, witness = found["fail"]
    if str(gap) != near["upper_exact"] or near["status"] != "exact":
        raise RuntimeError("unverified verdict radius")
    q = m.domain.index(*CENTER)
    w = m.domain.index(*witness)
    delta = tuple(j - i for i, j in zip(q, w))
    if not (delta[0] < 0 and delta[1] > 0 and delta[2] == 0):
        raise RuntimeError("unexpected witness")
    settings = {
        "anchor": q,
        "failure": w,
        "temperature_only": (w[0], q[1], 0),
        "top_p_only": (q[0], w[1], 0),
        "temperature_inward": (w[0] + 1, w[1], 0),
        "top_p_inward": (w[0], w[1] - 1, 0),
    }
    out = {}
    reference = m.lookup(*CENTER)["ids"]
    for name, pos in settings.items():
        point = m.domain.values(pos)
        a = m.lookup(*point)
        if a["verdict"] != ("fail" if name == "failure" else "pass"):
            raise ValueError("unexpected witness control")
        out[name] = {
            "label": a["label"],
            "coordinates": point,
            "bits": list(struct.unpack("<3I", struct.pack("<3f", *point))),
            "ids_sha256": seq_hash(a["ids"]),
            "tokens": len(a["ids"]),
            "first_difference": divergence(reference, a["ids"]),
            "verdict": a["verdict"],
        }
    return {
        "point_delta": delta,
        "box_counts": dict(boxes),
        "radius": str(gap),
        "first_unknown": str(found["unknown"][0]),
        "checks": out,
    }


# Every optimal walk starts at 1. Its next step is forced to be the
# smallest neighbor. Going back is allowed, and is the smallest return.
SMALL = """
def run(fn):
    import itertools
    for p in itertools.permutations(range(1,5)):
        for k in range(1,9):
            def paths(i, n):
                if n == 1: return (p[i],)
                return (p[i],) + min(paths(j,n-1) for j in (i^1, i^2))
            expected = min(paths(i,k) for i in range(4))
            assert fn([list(p[:2]),list(p[2:])], k) == list(expected)
run(minPath)
"""
LARGE = """
def run(fn):
    import random
    r=random.Random(74175)
    for n in (3,4,5,8,11,17,24):
        for k in (1,2,3,7,12,30,51):
            p=list(range(1,n*n+1))
            r.shuffle(p)
            t=p.index(1)
            u,v=divmod(t,n)
            adj=min(z for i,z in enumerate(p) if abs(i//n-u)+abs(i%n-v)==1)
            expected=([1,adj]*k)[:k]
            assert fn([p[i:i+n] for i in range(0,n*n,n)], k) == expected
run(minPath)
"""


def grade(root, data, context, out):
    from code_check import IMAGE, isolated
    from deep_grade import extract_code, split, suite

    fn, reference, official = suite(data)["he129"]
    if fn != "minPath":
        raise ValueError("unexpected task")
    checks = {
        "official": official,
        "enumeration": SMALL,
        "walks": LARGE,
    }

    def run(source, test):
        return isolated([{"code": source, "test": test}], context)

    controls = {}
    for key, test in checks.items():
        a = run(reference, test)
        b = run("def minPath(g,k): return [1]*k", test)
        if (a, b) != ("pass", "fail"):
            raise RuntimeError("broken grader controls")
        controls[key] = [a, b]
    wide = SamplingMap.open(root / "wide" / FILE)
    record = points(wide)
    record.update(image=IMAGE, controls=controls, groups={})
    tried = {}
    for group in ("wide", "longgrid"):
        m = wide if group == "wide" else SamplingMap.open(root / group / FILE)
        records = []
        for j, a in enumerate(m.answers, 1):
            kind, final = split(a["text"], True, "nanbeige")
            if kind != "active" or not final or a["stop"] != "eog":
                raise ValueError("incomplete final")
            source = extract_code(final, fn)
            digest = hashlib.sha256(source.encode()).hexdigest()
            if digest not in tried:
                results = {k: run(source, v) for k, v in checks.items()}
                if results["official"] != "pass":
                    results["load"] = run(source, "assert callable(minPath)")
                tried[digest] = results
            if tried[digest]["official"] != a["verdict"]:
                raise RuntimeError("fresh grading changed verdict")
            records.append(dict(label=j, program_sha256=digest, **tried[digest]))
            print(group, j, tried[digest], flush=True)
        record["groups"][group] = records
    record["unique_programs"] = len(tried)
    out.write_text(json.dumps(record, indent=2) + "\n")


def native(data, model, raw, evidence, out, until):
    from sampling_maps import LlamaCpp
    from thinking import CONTEXT, render, template

    m = SamplingMap.open(raw)
    engine = LlamaCpp(model, context=CONTEXT)
    meta = m.metadata
    fmt, sha = template(model)
    prompt, _ = render(fmt, "he129", data, True)
    if (
        sha != meta["template_sha256"]
        or hashlib.sha256(prompt.encode()).hexdigest() != meta["prompt_sha256"]
    ):
        raise ValueError("prompt changed")
    observed = engine.prepare(prompt, meta["top_k"], meta["max_tokens"])
    if (
        json.loads(json.dumps(observed)) != meta["profile"]
        or file_hash(_core.__file__) != meta["core_sha256"]
    ):
        raise ValueError("profile changed")
    targets = json.loads(evidence.read_text())["checks"]
    out.mkdir(exist_ok=True, parents=True)
    file = out / "controls.jsonl"
    prev = (
        {json.loads(s)["name"] for s in file.read_text().splitlines()} if file.exists() else set()
    )
    with file.open("a") as f:
        for name, rec in targets.items():
            if name in prev or time.time() > until - 180:
                continue
            x = tuple(rec["coordinates"])
            expected = m.lookup(*x)
            start = time.perf_counter()
            ids, heads = engine.reference(
                prompt, meta["seed"], meta["top_k"], meta["max_tokens"], x
            )
            elapsed = time.perf_counter() - start
            if seq_hash(ids) != rec["ids_sha256"] or list(ids) != expected["ids"]:
                raise RuntimeError("native output differs from witness")
            draws = _core.draws(meta["seed"], len(ids))
            if len(heads) != len(ids) or not all(
                h.ids[_core.select(h.scores, u, *x)] == i for i, h, u in zip(ids, heads, draws)
            ):
                raise ValueError("scalar selector differs")
            path = out / (name + ".bin")
            with path.open("wb") as stream:
                for i, h in zip(ids, heads):
                    stream.write(struct.pack("<I", i) + h.pack())
            row = {
                "name": name,
                "settings": x,
                "tokens": len(ids),
                "sequence": seq_hash(ids),
                "seconds": elapsed,
                "trace": file_hash(path),
                "scalar": True,
                "native": True,
                "eog": engine.eog(ids[-1]),
            }
            print(json.dumps(row), file=f, flush=True)
            print(name, len(ids), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("grade", "native", "geometry"))
    p.add_argument("data", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs/graded"))
    p.add_argument("--context")
    p.add_argument("--model", type=Path, default=Path("models/nanbeige.gguf"))
    p.add_argument("--raw", type=Path, default=Path("runs/wide") / FILE)
    p.add_argument("--out", type=Path, default=Path("runs/witness"))
    p.add_argument("--until", type=float)
    args = p.parse_args()
    if args.phase == "geometry":
        export_geometry(args.root, args.evidence)
    elif args.phase == "grade":
        grade(args.root, args.data, args.context, args.evidence)
    else:
        if not args.until:
            p.error("supply --until as an absolute Unix time")
        native(args.data, args.model, args.raw, args.evidence, args.out, args.until)
