"""Prefix traversal, certified searches, resource limits and checkpoint recovery."""

from __future__ import annotations

import heapq
import math
import shutil
import time

import psutil

from . import _core
from .analysis import Bounds, divergence
from .backends import MissingPrefix, file_hash
from .checkpoint import CheckpointStore, Node
from .domain import Domain, Metric
from .map import SamplingMap
from .storage import canonical, require, sha


class Scheduler:
    def __init__(self, mode, metric):
        self.mode = mode
        self.metric = metric
        self.queue = []
        self.pending = {}

    def add(self, node, blocked=False):
        self.pending[node.id] = node
        if blocked:
            return
        if self.mode == "nearest":
            priority = min(self.metric.lower(b) for b in node.regions)
        elif self.mode == "bounded_dfs":
            priority = (-len(node.prefix), min(self.metric.lower(b) for b in node.regions))
        elif self.mode == "volume":
            priority = -sum(self.metric.domain.measure(b) for b in node.regions)
        elif self.mode == "level":
            priority = len(node.prefix)
        else:
            priority = -node.id
        heapq.heappush(self.queue, (priority, node.id))

    def take(self, size):
        out = []
        while self.queue and len(out) < size:
            node = self.pending[self.queue[0][1]]
            if out and len(out[-1].prefix) != len(node.prefix):
                break
            heapq.heappop(self.queue)
            out.append(node)
        return out


class MapBuilder:
    def __init__(
        self,
        model,
        domain=None,
        mode="strict",
        *,
        strategy=None,
        checker=None,
        solver_visits=8000000,
        solver_fragments=1000000,
    ):
        self.model = model
        self.domain = domain if domain is not None else Domain()
        self.mode = mode
        require(mode in ("strict", "fast"), "invalid arithmetic mode")
        if (
            mode == "strict"
            and model.batch_capacity > 1
            and not getattr(model, "batch_invariant", False)
        ):
            raise ValueError("strict mode requires one sequence per model evaluation")
        self.strategy = strategy or ("dfs" if mode == "strict" else "level")
        require(
            self.strategy in ("dfs", "volume", "level", "nearest", "bounded_dfs"),
            "unknown traversal strategy",
        )
        self.checker = checker
        self.visits = solver_visits
        self.fragments = solver_fragments
        self.last_map = None
        self.last_report = None
        self.stop_requested = False

    def request_stop(self, *args):
        self.stop_requested = True

    def build(self, prompt, seed=42, top_k=20, max_tokens=16, checkpoint=None, **options):
        return self._run(prompt, seed, top_k, max_tokens, checkpoint, "build", **options)

    def stability(self, prompt, seed=42, top_k=20, max_tokens=16, checkpoint=None, **options):
        self._run(prompt, seed, top_k, max_tokens, checkpoint, "stability", **options)
        return self.last_report

    def search(self, prompt, seed=42, top_k=20, max_tokens=16, checkpoint=None, **options):
        self._run(prompt, seed, top_k, max_tokens, checkpoint, "search", **options)
        return self.last_report

    def resume(self, checkpoint, **options):
        manifest = CheckpointStore.read_manifest(checkpoint)
        task = manifest["task"]
        return self._run(
            task["prompt"],
            task["seed"],
            task["top_k"],
            task["max_tokens"],
            checkpoint,
            task["goal"],
            resume=True,
            anchor=task["anchor"],
            config=manifest.get("config"),
            **options,
        )

    def _run(
        self,
        prompt,
        seed,
        top_k,
        max_tokens,
        checkpoint,
        goal,
        *,
        max_nodes=None,
        max_seconds=None,
        max_regions=2000000,
        max_ram_gib=48,
        min_disk_mib=256,
        anchor=None,
        resume=False,
        config=None,
        record_head=None,
        progress=None,
        compact=False,
    ):
        require(isinstance(prompt, str), "prompt must be a string")
        require(type(top_k) is int and 1 <= top_k <= 128, "top-k outside [1,128]")
        require(type(max_tokens) is int and 1 <= max_tokens <= 1000000, "invalid generation limit")
        require(type(seed) is int and 0 <= seed < 0xFFFFFFFF, "invalid seed")
        require(
            max_nodes is None or type(max_nodes) is int and max_nodes >= 0, "invalid node budget"
        )
        require(
            max_seconds is None or math.isfinite(max_seconds) and max_seconds >= 0,
            "invalid time budget",
        )
        require(
            max_regions >= 1 and max_ram_gib > 0 and min_disk_mib >= 0, "invalid resource limit"
        )
        require(goal != "search" or self.checker is not None, "verdict search requires a checker")
        require(
            not compact or (goal == "stability" and not checkpoint),
            "compact certificates require a single uninterrupted stability query",
        )
        require(
            not checkpoint or self.checker is None or callable(getattr(self.checker, "spec", None)),
            "checkpointed checkers must supply a stable spec()",
        )
        self.stop_requested = False
        self.last_map = None
        self.last_report = None
        begin = time.monotonic()
        q = self.domain.anchor(anchor)
        metric = Metric(self.domain, q)
        strategy = (
            self.strategy
            if goal == "build"
            else (
                "bounded_dfs" if goal == "search" and self.strategy == "bounded_dfs" else "nearest"
            )
        )
        scheduler = Scheduler(strategy, metric)
        _core.validate()
        solver = _core.IntervalSolver(self.domain.native, self.visits, self.fragments)
        draws = _core.draws(seed, max_tokens, self.model.rng)
        profile = self.model.prepare(prompt, top_k, max_tokens)
        identity = {
            "mode": self.mode,
            "profile": profile,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "prompt_sha256": sha(prompt.encode()),
            "seed": seed,
            "rng": self.model.rng,
            "native": _core.native_profile(),
            "core_sha256": file_hash(_core.__file__),
            "draws_sha256": sha(canonical(draws)),
            "strategy": strategy,
            "checker": self.checker.spec() if hasattr(self.checker, "spec") else None,
        }
        task = {
            "prompt": prompt,
            "seed": seed,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "goal": goal,
            "anchor": self.domain.values(q),
        }
        manifest = {
            "version": 1,
            "domain": self.domain.spec(),
            "identity": identity,
            "task": task,
            "config": config,
        }
        if compact:
            from .certificate import certify

            return certify(
                self,
                solver,
                draws,
                metric,
                identity,
                task,
                begin,
                max_nodes,
                max_seconds,
                record_head,
            )
        store = CheckpointStore(checkpoint, manifest, resume) if checkpoint else None
        try:
            return self._traverse(
                store,
                scheduler,
                solver,
                draws,
                identity,
                task,
                begin,
                max_nodes,
                max_seconds,
                max_regions,
                max_ram_gib,
                min_disk_mib,
                resume,
                record_head,
                progress,
            )
        finally:
            if store:
                store.close()

    def _traverse(
        self,
        store,
        scheduler,
        solver,
        draws,
        identity,
        task,
        begin,
        max_nodes,
        max_seconds,
        max_regions,
        max_ram_gib,
        min_disk_mib,
        resume,
        record_head,
        progress,
    ):
        metric = scheduler.metric
        goal = task["goal"]
        leaves = {}
        changed = {}
        if resume:
            active, stats, last_id = store.load()
            _core.RegionIndex(self.domain.full, [b for n in active for b in n.regions])
            for n in active:
                if n.answer is None:
                    scheduler.add(n)
                else:
                    leaves[n.id] = n
        else:
            last_id = 0
            stats = {
                "nodes": 0,
                "depths": {},
                "seconds": 0.0,
                "split_s": 0.0,
                "grade_s": 0.0,
                "regions": 1,
                "peak_rss": 0,
                "attempts": 0,
                "missing": 0,
                "budget_refusals": 0,
            }
            root = Node(0, -1, (), [self.domain.full])
            changed[0] = root
            scheduler.add(root)
            if store:
                store.save(changed, stats, last_id)
        stats["attempts"] += 1
        stats["start_nodes"] = stats["nodes"]
        stats["setup_s"] = time.monotonic() - begin
        elapsed_before = stats["seconds"]
        process = psutil.Process()
        batch = (
            self.model.batch_capacity if self.mode == "fast" and scheduler.mode == "level" else 1
        )
        reference = None
        nearest = {}

        def register(n):
            nonlocal reference
            if goal == "build":
                return
            v = n.answer["verdict"]
            d = min(metric.lower(b) for b in n.regions)
            if d == 0:
                reference = n
            if v in ("pass", "fail") and (v not in nearest or d < nearest[v]):
                nearest[v] = d

        for n in leaves.values():
            register(n)
        reason = "complete"

        def update():
            stats["seconds"] = elapsed_before + time.monotonic() - begin
            stats["peak_rss"] = max(stats["peak_rss"], process.memory_info().rss)
            stats["last_backend"] = self.model.stats()
            stats["pending"] = len(scheduler.pending)

        def save():
            update()
            if store:
                store.save(changed, stats, last_id)
            if progress:
                progress(dict(stats))

        try:
            while scheduler.queue:
                if self.stop_requested:
                    reason = "interrupted"
                    break
                if reference is not None:
                    if goal == "stability":
                        reason = "anchor_complete"
                        break
                    v = reference.answer["verdict"]
                    if v not in ("pass", "fail"):
                        reason = "ungraded_anchor"
                        break
                    best = nearest.get("pass" if v == "fail" else "fail")
                    if best is not None:
                        if scheduler.mode == "bounded_dfs":
                            if scheduler.queue[0][0][1] >= best:
                                heapq.heappop(scheduler.queue)
                                stats["pruned"] = stats.get("pruned", 0) + 1
                                continue
                        elif scheduler.queue[0][0] >= best:
                            reason = "nearest_bound"
                            break
                if max_nodes is not None and stats["nodes"] >= max_nodes:
                    reason = "node_limit"
                    break
                if max_seconds is not None and time.monotonic() - begin >= max_seconds:
                    reason = "time_limit"
                    break
                if stats["nodes"] % 32 == 0 or stats["nodes"] == stats["start_nodes"]:
                    update()
                    if process.memory_info().rss >= max_ram_gib * (1 << 30):
                        reason = "ram_limit"
                        break
                    if store and shutil.disk_usage(store.path).free < min_disk_mib * (1 << 20):
                        reason = "disk_limit"
                        break
                if store and store.due(stats["nodes"]):
                    save()
                todo = scheduler.take(
                    batch if max_nodes is None else min(batch, max_nodes - stats["nodes"])
                )
                try:
                    heads = self.model.batch([node.prefix for node in todo])
                except MissingPrefix:
                    if len(todo) != 1:
                        raise
                    stats["missing"] += 1
                    if goal != "build" and reference is None:
                        reason = "missing_anchor"
                        break
                    continue
                require(len(heads) == len(todo), "incomplete batch")
                halt = False
                for n, h in zip(todo, heads):
                    if len(h.ids) != task["top_k"]:
                        raise ValueError("head width changed during generation")
                    if record_head:
                        record_head(n.prefix, h)
                    depth = len(n.prefix)
                    start = time.perf_counter()
                    try:
                        split, details = solver.split(h.scores, draws[depth], n.regions)
                    except _core.BudgetExceeded:
                        stats["budget_refusals"] += 1
                        if goal != "build" and reference is None:
                            reason = "solver_limit"
                            halt = True
                            break
                        continue
                    stats["split_s"] += time.perf_counter() - start
                    count = stats["regions"] - len(n.regions) + sum(len(s) for s in split.values())
                    if count > max_regions:
                        reason = "region_limit"
                        halt = True
                        break
                    children = []
                    for rank, areas in split.items():
                        token = h.ids[rank]
                        prefix = n.prefix + (token,)
                        child = Node(last_id + len(children) + 1, n.id, prefix, areas)
                        eog = self.model.eog(token)
                        if eog or len(prefix) == task["max_tokens"]:
                            text = self.model.decode(prefix)
                            verdict = None
                            if self.checker:
                                start = time.perf_counter()
                                try:
                                    verdict = self.checker(text)
                                except TimeoutError:
                                    verdict = "timeout"
                                except Exception:  # noqa: BLE001 - isolate checker failures
                                    verdict = "error"
                                stats["grade_s"] += time.perf_counter() - start
                            child.answer = {
                                "ids": list(prefix),
                                "text": text,
                                "verdict": verdict,
                                "stop": "eog" if eog else "limit",
                            }
                        children.append(child)
                    # A prefix is committed as one unit. No partial split is observable.
                    scheduler.pending.pop(n.id)
                    if store:
                        changed[n.id] = Node(n.id, n.parent, n.prefix, [])
                    for child in children:
                        if child.answer is None:
                            scheduler.add(child)
                        else:
                            leaves[child.id] = child
                            register(child)
                        if store:
                            changed[child.id] = child
                    last_id += len(children)
                    stats["nodes"] += 1
                    stats["regions"] = count
                    stats["depths"][str(depth)] = stats["depths"].get(str(depth), 0) + 1
                    for k, v in details.items():
                        stats[k] = stats.get(k, 0) + v
                if halt:
                    break
        except (MemoryError, KeyboardInterrupt):
            # Leave the last atomic transaction untouched if interrupted mid-commit.
            raise
        except Exception:
            if store:
                save()
            raise
        if reason == "complete" and scheduler.pending:
            reason = "nearest_bound" if stats.get("pruned") else "unresolved"
        stats["reason"] = reason
        save()
        answers = []
        regions = []
        for i in sorted(leaves):
            n = leaves[i]
            answers.append(n.answer)
            regions.extend((*r, len(answers)) for r in n.regions)
        for i in sorted(scheduler.pending):
            regions.extend((*r, 0) for r in scheduler.pending[i].regions)
        result = SamplingMap(
            self.domain, answers, regions, {**identity, "stats": stats, "goal": goal}
        )
        self.last_map = result
        if goal != "build":
            report = result.stability(*self.domain.values(metric.anchor))
            if reference is not None:
                # A non-anchor pending prefix already proves a token change.
                bounds = Bounds(metric)
                for i, n in enumerate((leaves[k] for k in sorted(leaves)), 1):
                    if n is not reference:
                        diff = divergence(reference.prefix, n.prefix)
                        for b in n.regions:
                            bounds.consider(b, diff, i)
                for n in scheduler.pending.values():
                    diff = divergence(reference.prefix, n.prefix)
                    for b in n.regions:
                        bounds.consider(b, diff)
                report["token"] = bounds.report()
                report["answer"] = reference.answer
            report["summary"] = result.summary()
            self.last_report = report
        return result
