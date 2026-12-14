"""Bounded local experiment runner. Run on the allocated host, with one GPU.

Each child is an explicit, reviewed experiment in this tree. Stop the process
group before the allocation deadline. No cloud API calls or credentials.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ["42", "71", "137", "2027", "8191", "65537", "409013", "104729"]


def plan(models, out):
    base = str(models / "nanbeige.gguf")
    folder = str(models)
    return [
        (
            "smoke",
            1800,
            ["full.py", folder, str(out / "smoke"), "--tasks", "0", "7", "--limit", "16"],
        ),
        (
            "pilot",
            5400,
            [
                "full.py",
                folder,
                str(out / "pilot"),
                "--aliases",
                "nanbeige",
                "qwen06",
                "smol",
                "phi",
                "mistral",
                "--seeds",
                "42",
                "71",
            ],
        ),
        (
            "schedules",
            4500,
            [
                "optimization.py",
                "schedules",
                folder,
                str(out / "schedules.jsonl"),
                "--aliases",
                "nanbeige",
                "qwen06",
                "smol",
                "phi",
                "mistral",
            ],
        ),
        (
            "batches",
            4500,
            [
                "optimization.py",
                "batch",
                folder,
                str(out / "batch.jsonl"),
                "--aliases",
                "nanbeige",
                "qwen06",
                "--repeat",
                "2",
            ],
        ),
        (
            "quants",
            9000,
            [
                "full.py",
                folder,
                str(out / "quants"),
                "--aliases",
                "nanbeigeq6",
                "nanbeigeq8",
                "nanbeigebf16",
                "qwen06q8",
                "qwen17",
                "--tasks",
                "0",
                "1",
                "4",
                "7",
                "--seeds",
                "42",
                "71",
            ],
        ),
        (
            "lengths",
            4500,
            [
                "lengths.py",
                base,
                "nanbeige",
                str(out / "lengths.jsonl"),
                "--tasks",
                "0",
                "1",
                "2",
                "3",
            ],
        ),
        ("scaling", 4500, ["scaling.py", "scaling", base, str(out / "scaling.jsonl")]),
        (
            "independent",
            3600,
            [
                "full.py",
                folder,
                str(out / "independent"),
                "--held-out",
                "--seeds",
                *SEEDS,
                "--seconds",
                "24",
                "--cap",
                "3072",
            ],
        ),
        ("checks", 1800, ["controls.py", folder, str(out / "checks.jsonl")]),
        ("density", 1800, ["density.py", base, str(out / "density.jsonl")]),
        ("compact", 1800, ["scaling.py", "compact", base, str(out / "compact.jsonl")]),
    ]


def terminate(proc):
    if proc.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(proc.pid, signal.SIGTERM)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait(timeout=5)


def run(models, out, start, seconds, dry=False):
    if not 0 < seconds <= 43200:
        raise ValueError("the budget must fit within 12 hours")
    if start.tzinfo is None or start.timestamp() > time.time():
        raise ValueError("provide the actual allocation start with UTC offset")
    end = start.timestamp() + seconds
    tasks = plan(models.resolve(), out.resolve())
    if dry:
        return {"stages": [(name, limit, cmd) for name, limit, cmd in tasks], "deadline": end}
    out.mkdir(parents=True, exist_ok=False)
    log = out / "campaign.jsonl"

    def record(data):
        with log.open("a") as f:
            print(
                json.dumps(
                    {**data, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
                ),
                file=f,
                flush=True,
            )
            os.fsync(f.fileno())

    record({"event": "allocation", "start": start.isoformat(), "seconds": seconds})
    elapsed = []
    for i, (name, nominal, cmd) in enumerate(tasks):
        remaining = end - time.time() - 20
        if i >= 2 and name not in ("independent", "checks"):
            remaining -= sum(t[1] for t in tasks[i + 1 :] if t[0] in ("independent", "checks"))
        # Reallocate unused pilot time in proportion to the remaining stage weights.
        limit = min(remaining, nominal)
        if i >= 2:
            weight = sum(t[1] for t in tasks[i:])
            limit = min(remaining, max(nominal, (end - time.time() - 20) * nominal / weight))
        if limit < 1:
            record(
                {"event": "skipped", "stage": name, "reason": "reserved for controls or exhausted"}
            )
            continue
        if i == 2:
            rows = out / "pilot" / "summary.jsonl"
            sample = (
                [json.loads(line) for line in rows.read_text().splitlines()]
                if rows.exists()
                else []
            )
            measured = sum(m["seconds"] for r in sample for m in r["methods"])
            per_case = measured / len(sample) if sample and measured > 0 else None
            record(
                {
                    "event": "pilot_review",
                    "elapsed": sum(elapsed),
                    "remaining": remaining,
                    "measured_seconds_per_case": per_case,
                    "projected_cases": int(remaining / per_case) if per_case else None,
                }
            )
        record({"event": "start", "stage": name, "limit": limit})
        clock = time.monotonic()
        timed_out = False
        with (out / (name + ".log")).open("xb") as f:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "experiments" / cmd[0]), *cmd[1:]],
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=os.name == "posix",
            )
            try:
                proc.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                terminate(proc)
        elapsed.append(time.monotonic() - clock)
        record(
            {
                "event": "end",
                "stage": name,
                "returncode": proc.returncode,
                "timeout": timed_out,
                "elapsed": elapsed[-1],
            }
        )
    return {"ledger": str(log), "elapsed": sum(elapsed), "remaining": max(0, end - time.time())}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--allocated-at", type=datetime.datetime.fromisoformat, required=True)
    p.add_argument("--seconds", type=int, default=43200)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args.models, args.out, args.allocated_at, args.seconds, args.dry_run)))
