from __future__ import annotations

import copy
import json

import pytest

from benchmarks.throughput import ROOT, compare


def evidence():
    ref = json.loads((ROOT / "trials/refhe4.json").read_bytes())
    trial = copy.deepcopy(ref)
    trial.update(mode="fast", reference=ref["digest"], digest="trial")
    return {"control": ref, "candidate": trial}


def test_paired_trial_requires_complete_head_coverage():
    pair = evidence()
    assert compare(pair)["candidate"]["ratio"] == 1
    assert compare(pair)["candidate"]["reference"] == "control"
    for field in ("trial_only", "reference_only", "different_heads", "different_candidate_lists"):
        data = evidence()
        data["candidate"]["heads"][field] = 1
        item = compare(data)["candidate"]
        assert item["status"] == "different" and "ratio" not in item
    for change in (
        {"complete": False},
        {"reference": None},
        {"labels_equal": False},
        {"heads_equal": False},
    ):
        data = evidence()
        data["candidate"].update(change)
        assert "ratio" not in compare(data)["candidate"]


def test_changed_workload_or_timing_cannot_be_compared():
    for field in ("seed", "limit", "case", "control", "total_s", "map_s"):
        data = evidence()
        data["candidate"][field] = 0
        with pytest.raises(ValueError):
            compare(data)
    for field in ("model_sha256", "context", "kv", "revision", "gpu_layers", "threads", "system"):
        data = evidence()
        data["candidate"]["profile"][field] = None
        with pytest.raises(ValueError):
            compare(data)
