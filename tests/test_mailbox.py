from __future__ import annotations

import json
import time

import pytest
from sampling_maps import FinalChecker

from experiments.live_verdict import Mailbox, request, write


def test_exchange_rejects_mismatched_results_and_skips_partial_answers(tmp_path):
    spool = tmp_path / "spool"
    judge = Mailbox(spool, until=time.time() + 30, timeout=1)
    final = FinalChecker(judge, enabled=True, opened=True)
    assert final.grade("incomplete", False) == "ungraded"
    assert not list(spool.iterdir())
    item = request("submission")
    dest = spool / (item["id"] + ".answer")
    write(dest, {"id": item["id"], "suite": "wrong", "verdict": "pass"})
    with pytest.raises(ValueError, match="wrong grade identity"):
        final.grade("private prefix</think>\nsubmission", True)
    receipt = {"id": item["id"], "suite": item["suite"], "verdict": "fail"}
    write(dest, receipt)
    assert final.grade("private prefix</think>\nsubmission", True) == "fail"
    assert json.loads((spool / "current.json").read_text()) == item
    assert len(judge.calls) == 1
    write(dest, {**receipt, "verdict": "incorrect status"})
    with pytest.raises(ValueError, match="invalid response"):
        judge("submission")


def test_timeout_separate_from_negative(tmp_path):
    judge = Mailbox(tmp_path, until=time.time() - 1)
    assert judge("anything") == "timeout"
    assert judge.calls[-1]["verdict"] == "timeout"
    assert request("anything")["id"] != request("anything\n")["id"]
