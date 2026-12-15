"""Online token certificates with at most seven live boxes in three dimensions."""

from __future__ import annotations

import time

from . import _core
from .analysis import Bounds
from .backends import MissingPrefix
from .domain import contains
from .map import SamplingMap


def subtract(outer, cut):
    """Split outer minus cut into up to six non-overlapping rectangular slabs."""
    mid = list(outer)
    for i in (0, 2, 4):
        if mid[i] >= cut[i + 1] or cut[i] >= mid[i + 1]:
            return [outer]
    pieces = []
    for i in (0, 2, 4):
        if mid[i] < cut[i]:
            piece = mid.copy()
            piece[i + 1] = cut[i]
            pieces.append(tuple(piece))
            mid[i] = cut[i]
        if mid[i + 1] > cut[i + 1]:
            piece = mid.copy()
            piece[i] = cut[i + 1]
            pieces.append(tuple(piece))
            mid[i + 1] = cut[i + 1]
    return pieces


def live_boxes(bounds):
    """Open max-norm ball plus the uncovered portions of six open axis intervals."""
    metric = bounds.metric
    anchor = metric.anchor
    full = metric.domain.full
    if bounds.best is None:
        return [full]
    radius = bounds.best.distance
    center = metric.interior(radius)
    boxes = [tuple(center)]
    for k, w in enumerate(bounds.directions):
        i = k // 2
        if k % 2 == 0:
            left = w.point[i] + 1 if w else 0
            right = center[k]
        else:
            left = center[k]
            right = w.point[i] if w else full[k]
        if left < right:
            stick = [v for x in anchor for v in (x, x + 1)]
            stick[2 * i : 2 * i + 2] = left, right
            boxes.append(tuple(stick))
    return boxes


def certify(
    builder, solver, draws, metric, identity, task, begin, max_nodes, max_seconds, record_head
):
    """Track only strict improvements. An earlier witness wins equal-distance ties."""
    bounds = Bounds(metric)
    boxes = [metric.domain.full]
    stats = {"nodes": 0, "max_live_boxes": 1, "split_s": 0.0, "reason": "anchor_complete"}
    point = metric.domain.values(metric.anchor)
    prefix = []
    advance = getattr(builder.model, "advance", None) if builder.model.batch_capacity == 1 else None
    done = False
    for j, u in enumerate(draws):
        if builder.stop_requested:
            stats["reason"] = "interrupted"
            break
        if max_nodes is not None and j >= max_nodes:
            stats["reason"] = "node_limit"
            break
        if max_seconds is not None and time.perf_counter() - begin >= max_seconds:
            stats["reason"] = "time_limit"
            break
        try:
            if j and advance:
                head = advance(prefix[-1], j)
            else:
                head = builder.model.head(tuple(prefix))
            if record_head:
                record_head(tuple(prefix), head)
            start = time.perf_counter()
            rank = _core.select(head.scores, u, *point)
            split, details = solver.split(head.scores, u, boxes)
        except MissingPrefix:
            stats["reason"] = "missing_anchor"
            break
        except _core.BudgetExceeded:
            stats["reason"] = "solver_limit"
            break
        if not any(contains(b, metric.anchor) for b in split[rank]):
            raise RuntimeError("direct selection disagrees with interval solver")
        for key, v in details.items():
            stats[key] = stats.get(key, 0) + v
        old = (bounds.best, *bounds.directions)
        for other, pieces in split.items():
            if other != rank:
                for b in pieces:
                    bounds.consider(b, j)
        if old != (bounds.best, *bounds.directions):
            boxes = live_boxes(bounds)
        stats["split_s"] += time.perf_counter() - start
        stats["max_live_boxes"] = max(len(boxes), stats["max_live_boxes"])
        prefix.append(head.ids[rank])
        stats["nodes"] += 1
        if builder.model.eog(prefix[-1]) or len(prefix) == len(draws):
            done = True
            break
    stats["seconds"] = time.perf_counter() - begin
    stats["last_backend"] = builder.model.stats()
    if done:
        text = builder.model.decode(tuple(prefix))
        try:
            verdict = (
                builder.checker(text)
                if builder.checker and not hasattr(builder.checker, "grade")
                else (
                    builder.checker.grade(text, builder.model.eog(prefix[-1]))
                    if builder.checker
                    else None
                )
            )
        except TimeoutError:
            verdict = "timeout"
        except Exception:  # noqa: BLE001 - isolate checker failures
            verdict = "error"
        answer = {
            "ids": list(prefix),
            "stop": "eog" if builder.model.eog(prefix[-1]) else "limit",
            "verdict": verdict,
            "text": text,
        }
        unknown = [metric.domain.full]
        for b in boxes:
            unknown = [s for outer in unknown for s in subtract(outer, b)]
        regions = [(*b, 1) for b in boxes] + [(*b, 0) for b in unknown]
        report = {
            "status": "known",
            "point": point,
            "answer": answer,
            "token": bounds.report(),
            "verdict": None,
        }
    else:
        regions = [(*metric.domain.full, 0)]
        report = {"status": "unknown_anchor", "point": point, "token": None, "verdict": None}
    builder.last_map = SamplingMap(
        metric.domain,
        [answer] if done else [],
        regions,
        {
            **identity,
            "stats": stats,
            "anchor": point,
            "goal": "stability",
            "token_certificate": {"anchor": point, "result": report.get("token")},
        },
    )
    report["summary"] = builder.last_map.summary()
    builder.last_report = report
    return builder.last_map
