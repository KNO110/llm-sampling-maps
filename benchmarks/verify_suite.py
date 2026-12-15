"""Verify the fixed HumanEval suite using only numeric records, without a model.

Run with Python 3.10+ from the repository. Add --replay to regenerate all 225
point controls with SciPy, including the 99 with a finite token radius.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
import struct
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

from verify_witness import certificate, inside, lower_bound, overlap, product, real, require

DATA = Path(__file__).resolve().parents[1] / "research/data"
RANGES = ((0.5995, 0.6005), (0.94995, 0.95005), (0, 0.02))
CENTER = (0.6, 0.95, 0.0)
HE117 = "nanbeige/he117-71"
INF = math.inf


def load(path):
    return json.loads((DATA / path).read_bytes())


def rows(path):
    return [json.loads(s) for s in (DATA / path).read_bytes().splitlines() if s.strip()]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


BASE = tuple(bits(lo) for lo, _ in RANGES)
SIZE = tuple(bits(hi) - bits(lo) + 1 for lo, hi in RANGES)
WIDTH = tuple(real(bits(hi)) - real(bits(lo)) for lo, hi in RANGES)


def index(point):
    return tuple(bits(x) - b for x, b in zip(point, BASE))


C = index(CENTER)


@lru_cache(maxsize=16384)
def displacement(axis, x, y):
    base = BASE[axis]
    return abs(real(base + x) - real(base + y)) / WIDTH[axis]


def distance(point, ref=C):
    return max(displacement(j, x, y) for j, (x, y) in enumerate(zip(point, ref)))


def project(box, ref=C):
    return tuple(max(lo, min(x, hi - 1)) for x, lo, hi in zip(ref, box[:6:2], box[1:6:2]))


def label_at(regions, point):
    # Disjointness and coverage are checked before any queries.
    return next(b[6] for b in regions if inside(point, b))


def grade(r, i):
    return r["details"][i - 1]["verdict"] if i > 0 else "pending"


def lcp(data, i, j):
    if i < 0:
        return data["pending_lcp"][-i - 1][j - 1]
    require(i != j and j > 0, "expected distinct labels and a terminal reference")
    return data["terminal_lcp"][max(i, j) - 1][min(i, j) - 1]


def verify_partition(r, data):
    name = r["name"]
    boxes = data["regions"]
    n = len(r["details"])
    pending = data.get("pending_lcp", [])
    require(len(boxes) == r["regions"] and r["digest"] == data["digest"], name)
    require(n == r["answers"] and len(data["terminal_lcp"]) == n, name)
    sizes = Counter()
    for b in boxes:
        require(len(b) == 7 and all(type(x) is int for x in b), name)
        require(all(0 <= a < z <= s for a, z, s in zip(b[:6:2], b[1:6:2], SIZE)), name)
        sizes[b[6]] += product(b[:6])
    require(set(sizes) == set(range(-len(pending), n + 1)) - {0}, "labels")
    require(not any(product(overlap(a, b)) for a, b in itertools.combinations(boxes, 2)), "overlap")
    require(sum(sizes.values()) == math.prod(SIZE) == int(r["points"]), "domain")
    require(sum(sizes[i] for i in sizes if i < 0) == int(r["unknown"]), "pending volume")
    require(r["complete"] == (not pending), "completion")
    for i, rec in enumerate(r["details"], 1):
        require(sizes[i] == int(rec["points"]) and len(data["terminal_lcp"][i - 1]) == i - 1, name)
        for j in range(1, i):
            require(0 <= lcp(data, i, j) < min(rec["tokens"], r["details"][j - 1]["tokens"]), "LCP")
    # Check every compressed pending descriptor against the direct LCP lengths.
    assigned = {}
    for lo, hi, rep, h in data.get("descriptors", []):
        require(0 <= lo < hi <= len(boxes) and 1 <= rep <= n, "descriptor")
        for pos in range(lo, hi):
            i = boxes[pos][6]
            require(i < 0 and pos not in assigned, "pending region")
            assigned[pos] = i
            v = pending[-i - 1]
            require(len(v) == n and v[rep - 1] == h == max(v), "representative")
            for j in range(1, n + 1):
                expected = h if j == rep else min(h, lcp(data, rep, j))
                require(expected == v[j - 1], "pending divergence")
    require(set(assigned) == {i for i, b in enumerate(boxes) if b[6] < 0}, "descriptor gap")


def nearest(r, data):
    boxes = data["regions"]
    anchor = label_at(boxes, C)
    require(grade(r, anchor) == r["anchor"] in ("pass", "fail"), "anchor")
    u = ell = tok = INF
    for b in boxes:
        if b[6] == anchor:
            continue
        d = distance(project(b))
        tok = min(tok, d)
        v = grade(r, b[6])
        if v not in ("pass", "fail"):
            ell = min(ell, d)
        elif v != r["anchor"]:
            u = min(u, d)
    for observable, lo, hi in (("token", tok, tok), ("verdict", min(ell, u), u)):
        rep = r["stability"][observable]
        status = "bounded" if lo < hi else "unchanged" if hi == INF else "exact"
        require(status == rep["status"], "radius classification")
        for key, x in (("lower_exact", lo), ("upper_exact", hi)):
            require(rep[key] == (None if x == INF else str(x)), "rational distance")
        if hi != INF:
            p = index(rep["point"])
            ident = label_at(boxes, p)
            require(
                distance(p) == hi and lcp(data, ident, anchor) == rep["first_difference"], "witness"
            )
            if observable == "verdict":
                require({grade(r, ident), r["anchor"]} == {"pass", "fail"}, "verdict")
    return u, ell


def pending_queries(data, extension):
    """Probe the ordinal midpoint of each terminal label's largest box."""
    before = finite = added = 0
    boxes = data["regions"]
    for i in range(1, len(data["terminal_lcp"]) + 1):
        largest = max((b for b in boxes if b[6] == i), key=lambda b: product(b[:6]))
        mid = tuple((a + z - 1) // 2 for a, z in zip(largest[:6:2], largest[1:6:2]))
        witnesses = [[] for _ in range(7)]
        known = [INF] * 7
        pending = [INF] * 7
        for b in boxes:
            if b[6] == i:
                continue
            q = project(b, mid)
            d = distance(q, mid)
            best = known if b[6] > 0 else pending
            best[0] = min(best[0], d)
            candidate = (d, lcp(data, b[6], i) + 1)
            witnesses[0].append(candidate)
            axes = [k for k in range(3) if q[k] != mid[k]]
            if len(axes) == 1:
                k = axes[0]
                side = 1 + 2 * k + int(q[k] > mid[k])
                best[side] = min(best[side], d)
                witnesses[side].append(candidate)
        if extension:
            require(len(extension[i - 1]) == 7, "missing followup")
            for candidates, (radius, pos) in zip(witnesses, extension[i - 1]):
                if candidates:
                    require(
                        F(radius) == min(d for d, _ in candidates)
                        and (F(radius), pos) in candidates,
                        "follow-up disagreement",
                    )
                else:
                    require(radius is pos is None, "missing partial witness")
        before += sum(a <= b for a, b in zip(known, pending))
        added += int(pending[0] < known[0])
        finite += sum(min(a, b) < INF for a, b in zip(known[1:], pending[1:]))
    return before, 7 * len(data["terminal_lcp"]), added, finite


def grid(width):
    axes = [[a + (b - a) * t / (width - 1) for t in range(width)] for a, b in RANGES]
    return [index(x) for x in itertools.product(*axes)]


def probes(name, method, width):
    if method == "grid":
        return grid(width)
    seed = int.from_bytes(hashlib.sha256(f"{name}/{method}".encode()).digest()[:4], "little")
    k = width**3 - 1
    if method == "sobol":
        from scipy.stats import qmc

        draws = qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(10)[:k]
    else:
        require(method == "random", "sampling method")
        rng = random.Random(seed)
        draws = [[rng.random() for _ in range(3)] for _ in range(k)]
    return [C] + [index(a + (b - a) * float(u) for (a, b), u in zip(RANGES, pt)) for pt in draws]


def node_count(r, data, labels):
    # A new terminal path contributes its prefixes beyond the longest prefix
    # already seen. The final ID needs no further model prediction.
    seen = []
    nodes = 0
    for i in sorted(set(labels)):
        old = max((1 + lcp(data, i, j) for j in seen), default=0)
        nodes += r["details"][i - 1]["tokens"] - old
        seen.append(i)
    return nodes


def replay_control(r, data, control):
    coords = probes(r["name"], control["method"], control["width"])
    require(
        len(set(coords)) == control["distinct"] == control["width"] ** 3 and C in coords, "design"
    )
    labels = [label_at(data["regions"], p) for p in coords]
    ref = labels[coords.index(C)]
    best = min((distance(p) for p, i in zip(coords, labels) if i != ref), default=INF)
    require(
        control["token"].get("distance") == (str(best) if best != INF else None), "point radius"
    )
    require(len(coords) == control["points"] == control["width"] ** 3, "design size")
    require(sum(r["details"][i - 1]["tokens"] for i in labels) == control["direct"], "token count")
    nodes = node_count(r, data, labels)
    require(
        nodes == control["prefixes"]
        and (len(set(labels)) == r["answers"]) == (nodes == r["nodes"]),
        "prefix count",
    )


def case117(r, data):
    boxes = data["regions"]

    def at(offset):
        return label_at(boxes, (C[0] + offset, C[1], 0))

    require(at(0) == 1 and grade(r, 1) == "pass" and grade(r, 2) == "fail", "HE117 labels")
    require([at(k) for k in (-702, -701, -700)] == [1, 2, 1], "adjacent temperatures")
    require(
        [t["tokens"] for t in r["details"][:2]] == [4415, 8848] and lcp(data, 1, 2) == 355, "HE117"
    )
    require(data["vowel_check"] == [[1, 1, 4], [2, 0, 5]], "recorded static checks")
    points = [(distance(q), grade(r, label_at(boxes, q))) for q in grid(9)]
    counts = Counter(g for _, g in points)
    require(counts == {"pass": 360, "fail": 288, "pending": 81}, "HE117 grid")
    require(min(d for d, g in points if g == "fail") == F(2098, 16777), "grid witness")
    require(min(d for d, g in points if g == "pending") == 1, "grid gap")
    return {"grid_9": counts, "grid_min": "2098/16777", "first_position": 356}


def live_queries():
    """Reconstruct the two known subsets by matching accepted program hashes."""
    certificate()  # Validate the full set of stored wide-domain boxes and labels first.
    wide = load("thinking/resolved.json")
    reference = load("thinking/witness.json")
    heads = load("thinking/live-compare.json")
    stamps = reference["groups"]["wide"]
    by_program = {x["program_sha256"]: x["label"] for x in stamps}
    require(len(by_program) == len(stamps), "ambiguous program")
    d = wide["domain"]
    c = reference["checks"]["anchor"]["bits"]
    span = [real(d[i + 1] - 1) - real(d[i]) for i in (0, 2, 4)]

    def cube(radius, closed=False):
        result = []
        for i, k in enumerate(c):
            delta = span[i] * radius
            a, z = real(k) - delta, real(k) + delta
            result.extend(
                [
                    lower_bound(
                        d[2 * i], k, lambda n, a=a: real(n) >= a if closed else real(n) > a
                    ),
                    lower_bound(
                        k, d[2 * i + 1], lambda n, z=z: real(n) > z if closed else real(n) >= z
                    ),
                ]
            )
        return result

    live = []
    for name in ("live", "live-repeat"):
        run = load(f"thinking/{name}.json")
        receipts = {r["id"]: r for r in rows(f"thinking/{name}-receipts.jsonl")}
        calls = run["calls"]
        labels = [by_program[receipts[t["id"]]["program_sha256"]] for t in calls]
        require(len(set(labels)) == len(receipts) == len(calls) == 9, "live checks")
        verdicts = [receipts[t["id"]]["verdict"] for t in calls]
        require(verdicts == [t["verdict"] for t in calls] == ["pass"] * 8 + ["fail"], "live grades")
        require(
            all(wide["labels"][i - 1]["grade"] == v for i, v in zip(labels, verdicts)),
            "wide grades",
        )
        require(len({x["suite"] for x in receipts.values()}) == 1, "mixed checker")
        boxes = [b for b in wide["regions"] if b[6] in labels]
        require(
            len(boxes) == 157
            and sum(product(b[:6]) for b in boxes) == int(run["summary"]["covered"]),
            "live coverage",
        )
        unknown = F(1973, 4194304)
        for closed in [False, True]:
            box = cube(unknown, closed)
            present = sum(product(overlap(box, b)) for b in boxes)
            require(
                present < product(box) if closed else present == product(box),
                "live unknown boundary",
            )
        radius = F(reference["radius"])
        require(
            radius < unknown
            and any(
                b[-1] == labels[-1] and inside(reference["checks"]["failure"]["bits"], b)
                for b in boxes
            ),
            "live witness",
        )
        inside_radius = cube(radius, False)
        require(
            sum(product(overlap(inside_radius, b)) for b in boxes if b[-1] in labels[:-1])
            == product(inside_radius),
            "live pass guarantee",
        )
        for key in ("geometric_verdict", "verdict"):
            v = run[key]
            require(v["lower_exact"] == v["upper_exact"] == str(radius), "live result")
        st = run["summary"]["stats"]
        require(st["reason"] == "nearest_bound" and not st["start_nodes"], "stopping rule")
        require(
            heads[name]["prefixes"] == st["nodes"] == 29060 and not heads[name]["different_heads"],
            "live heads",
        )
        require(st["last_backend"]["replayed_tokens"] == 7734, "replay")
        live.append(
            {
                "labels": labels,
                "elapsed_s": run["elapsed"],
                "exchange_s": sum(t["elapsed"] for t in calls),
                "first_check_s": calls[0]["elapsed"],
                "unknown": str(unknown),
            }
        )
    require(live[0]["labels"] == live[1]["labels"], "different histories")
    return live


def fork_replay(row):
    """One-step diagnostic. Use rounded math.exp as a portable proxy for expf."""
    strip = load("thinking/strip.json")
    scores = [float(real(v)) for v in row["logit_bits"]]
    require(len(scores) == strip["retained"] and row["position"] == strip["first"] + 1, "fork")
    u = float.fromhex(row["draw"])

    def rounded(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def rank(temp, kind):
        sums = []
        total = 0.0
        for z in scores:
            if kind == "original":
                w = rounded(math.exp(rounded(rounded(z / temp) - rounded(scores[0] / temp))))
            elif kind == "subtract_first":
                w = rounded(math.exp(rounded(rounded(z - scores[0]) / temp)))
            else:
                w = math.exp((z - scores[0]) / temp)
            total += w
            sums.append(total)
        return next(i for i, s in enumerate(sums) if s >= u * total)

    tests = {}
    for mode in ("original", "subtract_first", "binary64"):
        ranks = [rank(float(real(strip["temperature_bits"] + k)), mode) for k in range(-128, 128)]
        if mode == "original":
            expected = [strip["pass_rank" if x == "P" else "fail_rank"] for x in strip["sequence"]]
            require(ranks == expected, "fork replay mismatch on this math library")
        tests[mode] = sum(a != b for a, b in itertools.pairwise(ranks))
        key = "changes" if mode == "original" else mode + "_changes"
        require(tests[mode] == strip[key], "different rank count on this math library")
    return tests


def check_trace_records(rows_by_task):
    """Verify displayed distances and directions of the two enlarged-domain certificates."""
    ranges = ((0.598, 0.602), (0.9498, 0.9502), (0.0, 0.04))
    base = [bits(lo) for lo, _ in ranges]
    span = [real(bits(hi)) - real(bits(lo)) for lo, hi in ranges]
    center = [bits(v) for v in CENTER]
    finite = 0
    for task, records in rows_by_task.items():
        trial = load(f"compute/certificates/anchor{task}.json")
        require(trial["directions_and_joint"] == len(records) == 7, "certificate query count")
        require(
            records[0][0] == trial["distance"] and records[0][2] == trial["first_difference"] + 1,
            "joint witness",
        )
        for side, (radius, q, first) in enumerate(records):
            if radius is None:
                require(q is first is None, "unexpected witness")
                continue
            finite += 1
            x = [a + i for a, i in zip(base, q)]
            require(
                all(a <= n <= bits(hi) for a, n, (_, hi) in zip(base, x, ranges)), "outside domain"
            )
            require(
                max(abs(real(n) - real(c)) / s for n, c, s in zip(x, center, span)) == F(radius)
                and 1 <= first <= trial["tokens"],
                "trace witness",
            )
            if side:
                j, positive = divmod(side - 1, 2)
                require(
                    [i for i in range(3) if x[i] != center[i]] == [j]
                    and (x[j] > center[j]) == bool(positive),
                    "direction",
                )
    require(finite == 7 and len(rows_by_task) == 2, "finite certificates")
    return finite


def verify(replay=False):
    checks = load("code-suite/checks.json")
    maps = load("code-suite/regions.json")
    trials = {}
    for folder in ("code", "code-qwen4"):
        for r in rows(f"{folder}/trials.jsonl"):
            if r["group"] == "primary":
                trials[r["alias"] + "/" + r["name"]] = r
    expected = {
        f"{m}/he{i}-{seed}"
        for m in ("nanbeige", "qwen4_35b")
        for seed in (71, 137)
        for i in (96, 37, 76, 104, 4, 154, 38, 117)
    }
    require(set(maps) == set(trials) == expected, "32 primary runs required")
    require(sum(len(obj["regions"]) for obj in maps.values()) == 598, "region count")
    verdicts = Counter()
    token = Counter()
    pending = {}
    upper = {}
    unknown = {}
    ratios = defaultdict(list)
    same = defaultdict(list)
    points = Counter()
    for key, r in trials.items():
        data = maps[key]
        verify_partition(r, data)
        upper[key], unknown[key] = nearest(r, data)
        verdicts[r["stability"]["verdict"]["status"]] += 1
        token[r["stability"]["token"]["status"]] += 1
        if not r["complete"]:
            pending[key] = pending_queries(data, checks["extensions"].get(key))
            continue
        require(node_count(r, data, range(1, r["answers"] + 1)) == r["nodes"], "complete tree")
        require(
            {(q["method"], q["width"]) for q in r["controls"]}
            == set(itertools.product(("grid", "random", "sobol"), (3, 5, 9)))
            and len(r["controls"]) == 9,
            "designs",
        )
        for q in r["controls"]:
            if replay:
                replay_control(r, data, q)
            t = r["stability"]["token"]["upper_exact"]
            if t is None:
                require(q["token"]["status"] == "unchanged", "constant control")
                continue
            require(q["token"]["status"] == "farther", "control status")
            ratio = F(q["token"]["distance"]) / F(t)
            require(ratio > 1, "reported control did not overestimate")
            design = f"{q['method']}_{q['points']}"
            ratios[design].append(ratio)
            points[design] += q["prefixes"]
            if q["prefixes"] == r["nodes"]:
                same[design].append(ratio)

    u, ell = min(upper.values()), min(unknown.values())
    require(
        all(v == INF for k, v in upper.items() if trials[k]["anchor"] == "fail"), "opposite change"
    )
    require(
        all(v == INF for k, v in unknown.items() if trials[k]["anchor"] == "fail"),
        "unresolved failure",
    )
    require(u == F(701, 16777) and ell == F(2070, 16777) and u < ell, "suite bounds")
    ref = {name: r["anchor"] for name, r in trials.items()}
    w = (C[0] - 701, C[1], 0)
    require(distance(w) == u, "witness distance")
    at_w = {k: grade(r, label_at(maps[k]["regions"], w)) for k, r in trials.items()}
    require(
        sum(v == "pass" for v in ref.values()) == 31 and at_w == {**ref, HE117: "fail"},
        "verdict vector",
    )
    require(unknown["nanbeige/he154-71"] == ell, "unresolved case")
    # Prove the failure slice on the entire open ball d < 706/16777.
    # Every other box of opposite or unknown grade is outside. The one
    # exceptional box covers the full p,m cross section at that T.
    rad = F(706, 16777)
    changes = [
        (k, b)
        for k, r in trials.items()
        for b in maps[k]["regions"]
        if grade(r, b[6]) != r["anchor"] and distance(project(b)) < rad
    ]
    require(len(changes) == 1 and changes[0][0] == HE117, "unexpected changes")
    b = changes[0][1]
    require(b[0] == w[0] and b[1] == w[0] + 1 and b[6] == 2, "failure slice")
    for j in (1, 2):
        require(b[2 * j] <= C[j] < b[2 * j + 1], "center")
        for x in (b[2 * j] - 1, b[2 * j + 1]):
            if 0 <= x < SIZE[j]:
                require(displacement(j, x, C[j]) >= rad, "incomplete slice")
    require(
        verdicts == {"unchanged": 25, "bounded": 4, "exact": 3}
        and token == {"unchanged": 14, "exact": 18},
        "statuses",
    )
    require(
        len(pending) == 7 and [sum(x) for x in zip(*pending.values())] == [211, 245, 0, 101],
        "pending queries",
    )
    require(
        sum(len(d.get("pending_lcp", [])) * len(d["terminal_lcp"]) for d in maps.values()) == 160,
        "pairs",
    )
    extensions = [q for trial in checks["extensions"].values() for case in trial for q in case]
    require(
        set(checks["extensions"]) == {"nanbeige/he76-71", "qwen4_35b/he154-137"}
        and len(extensions) == 77
        and sum(q[0] is not None for q in extensions) == 39,
        "follow-ups",
    )
    exact = [v for count in ratios.values() for v in count]
    equal = [v for count in same.values() for v in count]
    require(
        len(exact) == 99 and len(equal) == 58 and all(len(q) == 11 for q in ratios.values()),
        "point comparison",
    )
    by_design = {
        key: {
            "median_pct": float(100 * (statistics.median(v) - 1)),
            "all_paths": len(same[key]),
            "prefixes": points[key],
        }
        for key, v in sorted(ratios.items())
    }
    return {
        "token": token,
        "verdict": verdicts,
        "first_opposite": str(u),
        "first_unresolved": str(ell),
        "witness": [float(real(o + x)) for o, x in zip(BASE, w)],
        "changed": HE117,
        "finite_radii": {k: str(v) for k, v in upper.items() if v != INF and v <= unknown[k]},
        "first_unresolved_by_case": {k: str(v) for k, v in unknown.items() if v != INF},
        "total_regions": sum(len(v["regions"]) for v in maps.values()),
        "all_paths_count": len(equal),
        "finite_control_count": len(exact),
        "complete_variable_prefixes": sum(
            r["nodes"]
            for r in trials.values()
            if r["complete"] and r["stability"]["token"]["status"] == "exact"
        ),
        "checked_117": case117(trials[HE117], maps[HE117]),
        "pending_queries": pending,
        "live": live_queries(),
        "rank_changes": fork_replay(checks["fork"]),
        "finite_trace_witnesses": check_trace_records(checks["certificates"]),
        "replayed": replay,
        "controls": by_design,
        "all_paths_median_pct": float(100 * (statistics.median(equal) - 1)),
        "range_ratio": [float(min(exact)), float(max(exact))],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="also regenerate and look up all controls (requires SciPy)",
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.replay), indent=2, allow_nan=False))
