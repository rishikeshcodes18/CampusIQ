import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from src.config import Settings, load_settings
from src.data.tools import MarkRow
from src.llm.answer import CalcStep, rules_result
from src.llm.client import ChatMessage
from src.llm.pass_answer import calc_answer
from src.llm.prompts import CANT_ANSWER, PASS_SYSTEM
from src.llm.step_check import check_steps, evaluate_expression
from src.retrieve.search import SearchResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 8)
NOAH_MARKS = [
    MarkRow(
        exam_id=1, exam_name="CAT1", max_marks=50, status="held", score=27.5, has_mark_row=True
    ),
    MarkRow(
        exam_id=2, exam_name="CAT2", max_marks=50, status="held", score=31.5, has_mark_row=True
    ),
    MarkRow(exam_id=3, exam_name="DA", max_marks=30, status="held", score=0, has_mark_row=True),
    MarkRow(
        exam_id=4,
        exam_name="FAT",
        max_marks=100,
        status="scheduled",
        score=None,
        has_mark_row=True,
    ),
]
RULE = SearchResult(
    chunk_id="reg-pass",
    text="Weightage: CAT1 15, CAT2 15, DA 30, FAT 40. Pass mark 50. FAT minimum 40%.",
    doc_id="regs",
    file_name="regs.pdf",
    page_start=16,
    page_end=16,
    heading_path="Regulations > Pass",
    extract_conf=1.0,
    ingested_at="2026-06-01T00:00:00+00:00",
    bm25_rank=1,
    vector_rank=1,
    rrf_score=0.03,
    rerank_score=0.9,
)
NOAH_STEPS = [
    {"label": "CAT1 scaled", "expression": "27.5 / 50 * 15", "result": "8.25"},
    {"label": "CAT2 scaled", "expression": "31.5 / 50 * 15", "result": "9.45"},
    {"label": "DA scaled", "expression": "0 / 30 * 30", "result": "0"},
    {"label": "Total so far", "expression": "8.25 + 9.45 + 0", "result": "17.7"},
    {"label": "Pass check", "expression": "17.7 >= 50", "result": "false"},
    {"label": "FAT needed", "expression": "(50 - 17.7) / 40 * 100", "result": "80.75"},
    {"label": "FAT minimum", "expression": "40 / 100 * 100", "result": "40"},
    {"label": "Higher of the two", "expression": "80.75 >= 40", "result": "true"},
]
FAT_SENTENCE = "Yes, you can still pass if you score at least 80.75 / 100 in the FAT."


def noah_reply(**overrides: Any) -> str:
    reply = {
        "answer": "You can still pass.",
        "cited_chunk_ids": ["reg-pass"],
        "rule_found": True,
        "grading_type": "absolute",
        "steps": NOAH_STEPS,
        "total_so_far": 17.7,
        "pass_mark": 50,
        "outcome": "can_pass",
        "needed_exam": "FAT",
        "needed_score": 80.75,
        "needed_max": 100,
    }
    return json.dumps({**reply, **overrides})


def with_step(index: int, **changes: str) -> list[dict[str, str]]:
    steps = [dict(step) for step in NOAH_STEPS]
    steps[index].update(changes)
    return steps


class ScriptedLlm:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[list[ChatMessage]] = []

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        self.calls.append(messages)
        return self.replies[len(self.calls) - 1]

    def retry_reason(self) -> str:
        return self.calls[1][-1].content


@pytest.fixture
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


def ask_noah(llm: ScriptedLlm, settings: Settings) -> str:
    data = [rules_result("pass_check", "BCSE202L", NOAH_MARKS)]
    assert data[0].open_exams == ["FAT"]
    question = "Will I pass BCSE202L?"
    return calc_answer(question, [RULE], TODAY, llm, settings, data).text


def test_noah_reply_gives_needed_fat_score_from_template(settings: Settings) -> None:
    llm = ScriptedLlm([noah_reply()])
    text = ask_noah(llm, settings)
    assert text.endswith(FAT_SENTENCE)
    assert "Total so far: 8.25 + 9.45 + 0 = 17.7" in text
    assert "You can still pass." not in text
    assert llm.calls[0][0].content == PASS_SYSTEM
    assert "CAT1: 27.5 / 50" in llm.calls[0][1].content


def test_wrong_scaled_step_is_rejected_and_retried_once(settings: Settings) -> None:
    wrong = noah_reply(steps=with_step(0, result="9"))
    llm = ScriptedLlm([wrong, noah_reply()])
    assert ask_noah(llm, settings).endswith(FAT_SENTENCE)
    assert len(llm.calls) == 2
    reason = llm.retry_reason()
    assert "step 'CAT1 scaled'" in reason
    assert "27.5 / 50 * 15 gives 8.25, not 9" in reason


def test_false_comparison_given_as_true_is_rejected(settings: Settings) -> None:
    wrong = noah_reply(steps=with_step(4, result="true"))
    llm = ScriptedLlm([wrong, wrong])
    assert ask_noah(llm, settings) == CANT_ANSWER
    assert len(llm.calls) == 2
    assert "step 'Pass check': 17.7 >= 50 is false, not true" in llm.retry_reason()


def test_fixed_field_without_matching_step_is_rejected(settings: Settings) -> None:
    wrong = noah_reply(total_so_far=18)
    llm = ScriptedLlm([wrong, wrong])
    assert ask_noah(llm, settings) == CANT_ANSWER
    assert "total_so_far 18.0 is not the result of any step" in llm.retry_reason()


def test_can_pass_with_needed_score_above_max_is_rejected(settings: Settings) -> None:
    steps = [*NOAH_STEPS, {"label": "Needed", "expression": "60 * 2", "result": "120"}]
    wrong = noah_reply(steps=steps, needed_score=120)
    llm = ScriptedLlm([wrong, wrong])
    assert ask_noah(llm, settings) == CANT_ANSWER
    assert "outcome can_pass, but needed_score 120.0 is above needed_max 100.0" in (
        llm.retry_reason()
    )


def test_cannot_pass_with_needed_score_within_max_is_rejected(settings: Settings) -> None:
    wrong = noah_reply(outcome="cannot_pass")
    llm = ScriptedLlm([wrong, wrong])
    assert ask_noah(llm, settings) == CANT_ANSWER
    assert "outcome cannot_pass" in llm.retry_reason()


def test_rule_found_needs_pass_fields(settings: Settings) -> None:
    wrong = noah_reply(outcome=None)
    llm = ScriptedLlm([wrong, wrong])
    assert ask_noah(llm, settings) == CANT_ANSWER
    assert "total_so_far, pass_mark and outcome must be set" in llm.retry_reason()


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("(50 - 17.7) / 40 * 100", 80.75),
        ("-3 + 2", -1.0),
        ("2 * (3 + 4) - 1", 13.0),
        (".5 + 1", 1.5),
        ("70 <= 72.4 < 80", True),
        ("80 <= 72.4 < 90", False),
        ("17.7 >= 50", False),
        ("80.75 ≥ 40", True),
    ],
)
def test_parser_works_out_arithmetic_and_comparisons(
    expression: str, expected: float | bool
) -> None:
    assert evaluate_expression(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "29.5 / 50 x 30",
        "max(80.75, 40)",
        "__import__('os')",
        "1 / 0",
        "(1 + 2",
        "1 +",
        "",
        "8.25 + 9.45 = 17.7",
        "40%",
    ],
)
def test_parser_refuses_anything_but_plain_arithmetic(expression: str) -> None:
    with pytest.raises(ValueError):
        evaluate_expression(expression)


def test_result_within_tolerance_passes(settings: Settings) -> None:
    step = CalcStep(label="Third", expression="1 / 3 * 15", result="5.0")
    rounded = CalcStep(label="Rounded", expression="2 / 3", result="0.67")
    tolerance = settings.chat.step_tolerance
    assert check_steps([step, rounded], tolerance) == [5.0, 0.67]
    with pytest.raises(ValueError, match="step 'Rounded'"):
        check_steps([rounded.model_copy(update={"result": "0.7"})], tolerance)


def test_needed_exam_must_be_an_exam_not_held_yet(settings: Settings) -> None:
    wrong = noah_reply(needed_exam="CAT1")
    llm = ScriptedLlm([wrong, wrong])
    assert ask_noah(llm, settings) == CANT_ANSWER
    assert "needed_exam CAT1 must be an exam not held yet: FAT" in llm.retry_reason()


def test_deep_nesting_is_rejected_not_crashed(settings: Settings) -> None:
    nested = CalcStep(label="Deep", expression="(" * 5000 + "1" + ")" * 5000, result="1")
    with pytest.raises(ValueError, match="step 'Deep': the expression is nested too deeply"):
        check_steps([nested], settings.chat.step_tolerance)
