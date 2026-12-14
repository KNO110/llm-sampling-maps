import pytest
from sampling_maps import Checker, Domain, FinalChecker, SamplingMap, completion
from sampling_maps.thinking import render_template


def test_generation_modes():
    template = "{{ messages[-1]['content'] }}\\n{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}"
    assert render_template(template, "Hello", thinking=True).endswith("<think>")
    assert render_template(template, "Hello", thinking=False).endswith("</think>")
    with pytest.raises(ValueError):
        render_template("{{ messages[-1]['content'] }}", "Hello", thinking=True)
    assert completion("notes", True, opened=True).state == "unfinished"
    assert completion("<think>\n\n</think> A", True).state == "empty"
    assert completion("A", True).state == "absent"
    assert completion("<think>notes</think> A", True).state == "active"
    assert completion("notes</think> A", True, opened=True).final == "A"
    assert completion("A", False).state == "disabled"
    assert completion("A", False, finished=False).final is None
    checker = FinalChecker(Checker("integer", 10), opened=True)
    assert checker.grade("10", True) == "ungraded"
    assert checker.grade("X</think> 10", False) == "ungraded"
    assert checker.grade("X</think> 10", True) == "pass"


def test_final_distance_and_incomplete_answer():
    d = Domain([0.5, 0.55, 0.6, 0.65, 1.0], 1.0, 0.0)
    answers = [
        {"text": t, "ids": [i], "stop": "eog", "verdict": v}
        for i, (t, v) in enumerate(
            [
                ("x</think> A", "pass"),
                ("y</think> A", "pass"),
                ("z</think> B", "pass"),
                ("x</think> C", "fail"),
                ("z</think> D", "fail"),
            ]
        )
    ]
    regions = [(i, i + 1, 0, 1, 0, 1, i + 1) for i in range(5)]
    m = SamplingMap(
        d,
        answers,
        regions,
        {"mode": "strict", "thinking": True, "thinking_opened": True, "anchor": (0.5, 1.0, 0.0)},
    )
    r = m.stability()
    assert r["token"]["upper"] < r["final_text"]["upper"] < r["verdict"]["upper"]
    assert m.lookup()["final_text"] == "A"
    m.answers[1]["stop"] = "limit"
    assert m.stability()["final_text"]["status"] == "bounded"


def test_compare_tokens_finals_and_verdicts_separately():
    d = Domain([0, 0.5, 1.0], 1.0, 0.0)
    regions = [(i, i + 1, 0, 1, 0, 1, i + 1) for i in range(3)]

    def example(base, outputs, grades):
        return SamplingMap(
            d,
            [
                {
                    "ids": [base + i],
                    "text": text,
                    "verdict": grade,
                    "stop": "limit" if i == 2 else "eog",
                }
                for i, (text, grade) in enumerate(zip(outputs, grades))
            ],
            regions,
            {"mode": "strict", "thinking": True, "checker": {"kind": "exact", "expected": "ok"}},
        )

    left = example(8, ["x</think> ok", "x</think> no", "x"], ["pass", "fail", "ungraded"])
    right = example(
        12, ["other</think> ok", "other</think> ok", "other"], ["pass", "pass", "error"]
    )
    assert left.compare(right)["different"] == "3"
    assert left.compare(right, field="final_text")["same"] == "1"
    assert left.compare(right, field="final_text")["unknown"] == "1"
    assert left.compare(right, field="verdict", numeric=True)["different"] == "1/3"
    right.metadata["checker"] = None
    with pytest.raises(ValueError, match="matching checkers"):
        left.compare(right, field="verdict", allow_different_profiles=True)
