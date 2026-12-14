"""Generate external tasks without executing or evaluating any candidate code on the GPU host."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
from sampling_maps import Checker, Domain, LlamaCpp, MapBuilder, _core
from sampling_maps.backends import file_hash
from tasks import ANCHOR, chat

OTHER = [
    (
        "json",
        "Output only valid JSON with exactly two fields, name set to Kai and count equal to three.",
        "json",
        {"name": "Kai", "count": 3},
    ),
    (
        "classify",
        "Classify the sentiment of 'I enjoyed the excellent service' as positive, neutral or negative. Return only the lowercase class.",
        "exact",
        "positive",
    ),
    (
        "uk",
        "Поверни лише одне ціле число. У шафі 25 книжок. 9 узяли. Скільки залишилося?",
        "integer",
        16,
    ),
    (
        "ru",
        "Вычисли произведение 37 и 9. Ответ должен состоять только из целого числа.",
        "integer",
        333,
    ),
    (
        "de",
        "Antworte nur mit einer ganzen Zahl. Welche Zahl ergibt 81 geteilt durch 3?",
        "integer",
        27,
    ),
    (
        "continuation",
        "Complete this list with the next three entries, separated by commas and spaces. Use only lowercase letters. monday, tuesday, wednesday,",
        "exact",
        "thursday, friday, saturday",
    ),
]


def load_inputs(root):
    spec = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks" / "datasets.json").read_text()
    )
    for name, s in spec.items():
        path = root / (name + ".parquet")
        if file_hash(path) != s["sha256"]:
            raise ValueError(f"{name} digest differs")
        records = pq.read_table(path).to_pylist()
        for i in random.Random(409013).sample(range(len(records)), 16 if name == "gsm8k" else 4):
            task = records[i]
            if name == "gsm8k":
                target = int(task["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
                yield name, i, chat("nanbeige", task["question"]), Checker("integer", target), 16
            else:
                extra = ""
                if name == "mbpp":
                    entry = re.search(r"assert\s+(\w+)\(", task["test_list"][0])[1]
                    extra = f"\nThe function must be named {entry}."
                prompt = chat(
                    "nanbeige",
                    task["prompt"] + extra,
                    "Implement the complete Python function described below. Keep its public name and signature. Return only the Python source, without explanations.",
                )
                yield name, i, prompt, None, 192
    for i, (name, task, kind, answer) in enumerate(OTHER):
        yield (
            name,
            i,
            chat("nanbeige", task, "Follow the user instructions."),
            Checker(kind, answer),
            32,
        )


def run(root, model, out):
    queue = list(load_inputs(root))
    engine = LlamaCpp(model, context=3072)
    d = Domain()
    grid = Domain([0.5, 1, 1.5], [0.9, 0.95, 1], [0.0, 0.05, 0.1])
    print(_core.calibrate(False), _core.calibrate(True), flush=True)
    out.mkdir()
    with (out / "summary.jsonl").open("x") as f:
        for name, i, prompt, checker, limit in queue:
            b = MapBuilder(engine, d if checker else grid, checker=checker)
            start = time.perf_counter()
            seed = 42
            heads = {}
            m = b.build(
                prompt,
                seed,
                max_tokens=limit,
                max_nodes=5000,
                max_seconds=50,
                record_head=heads.setdefault,
            )
            seconds = time.perf_counter() - start
            anchor = m.lookup(*ANCHOR)
            verified = False
            if anchor["status"] == "known":
                ids, trace = engine.reference(prompt, seed, 20, limit, ANCHOR)
                if tuple(anchor["ids"]) != ids or any(
                    heads.get(ids[:t]) != h for t, h in enumerate(trace)
                ):
                    raise ValueError("native control mismatch")
                verified = True
            file = out / f"{name}-{i}.lsmap"
            m.save(file)
            token = m.stability().get("token") or {}
            row = {
                "dataset": name,
                "i": i,
                "limit": limit,
                "seed": seed,
                "points": str(m.domain.count),
                "unknown": str(m.counts[0]),
                "answers": len(m.answers),
                "nodes": m.metadata["stats"]["nodes"],
                "seconds": seconds,
                "verified": verified,
                "stop": m.metadata["stats"]["reason"],
                "pass_answers": sum(a["verdict"] == "pass" for a in m.answers) if checker else None,
                "radius": token.get("upper"),
                "anchor_grade": anchor.get("verdict"),
                "sha": file_hash(file),
            }
            print(json.dumps(row), file=f, flush=True)
            print(name, i, row["nodes"], row["answers"], row["unknown"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.datasets, args.model, args.output)
