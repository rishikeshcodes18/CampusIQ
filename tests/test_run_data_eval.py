import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest

from eval import run_data_eval
from eval.run_data_eval import (
    DataQuestion,
    DataQuestionResult,
    build_data_report,
    evaluate_data_question,
    failed_data_result,
    require_seed_data,
    save_data_report,
    search_question_rules,
)
from eval.run_llm_eval import load_question_file
from src import cli
from src.cli_format import format_data_eval_report
from src.config import Settings, load_settings
from src.data.db import Database
from src.errors import EvalError, LlmError
from src.ingest.courses import load_courses
from src.llm import ask as ask_module
from src.llm.ask import AskServices
from src.llm.client import ChatMessage
from src.llm.prompts import CLASS_SYSTEM, PASS_SYSTEM
from src.llm.router import ROUTER_SYSTEM
from src.retrieve.search import SearchResult, SearchScope, SearchServices

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = Path(__file__).resolve().parent / "fixtures" / "courses.json"
TODAY = date(2026, 12, 8)
REGULATIONS = "Academic_Regulations_5.0_1"

SEED_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S001', 'Fake One', 1, 1, '2023');
INSERT INTO students VALUES ('S002', 'Fake Two', 1, 1, '2023');
INSERT INTO courses (code, name, grading_type, course_type)
    VALUES ('BCSE303L', 'Operating Systems', NULL, 'theory');
INSERT INTO exams VALUES (1, 'BCSE303L', '2026-WIN', 'CAT1', 50, 'held');
INSERT INTO exams VALUES (2, 'BCSE303L', '2026-WIN', 'FAT', 100, 'scheduled');
INSERT INTO enrollments VALUES ('S001', 'BCSE303L', '2026-WIN', 1);
INSERT INTO enrollments VALUES ('S002', 'BCSE303L', '2026-WIN', 1);
INSERT INTO marks VALUES ('S001', 1, 1, 0);
INSERT INTO marks VALUES ('S001', 2, 1, NULL);
INSERT INTO marks VALUES ('S002', 1, 1, 40);
"""

ROUTES: dict[str, dict[str, Any]] = {
    "Will I pass OS?": {"intents": ["rules", "marks"], "course": "OS"},
    "What is the class average of CAT1 in OS?": {
        "intents": ["class_marks"],
        "course": "OS",
        "exam": "CAT1",
    },
}
STEPS = [
    {"label": "CAT1 scaled", "expression": "0 / 50 * 50", "result": "0"},
    {"label": "Pass check", "expression": "0 >= 50", "result": "false"},
    {"label": "FAT needed", "expression": "(50 - 0) / 50 * 100", "result": "100"},
]
CLASS_STEPS = [{"label": "Average", "expression": "(0 + 40) / 2", "result": "20"}]


class EvalLlm:
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if system == ROUTER_SYSTEM:
            return json.dumps(ROUTES[user])
        if system == CLASS_SYSTEM:
            return json.dumps({"answer": "The average is 20.", "steps": CLASS_STEPS})
        assert system == PASS_SYSTEM
        return json.dumps(
            {
                "answer": "You need 100 in FAT.",
                "cited_chunk_ids": ["reg-new"],
                "rule_found": True,
                "grading_type": "absolute",
                "steps": STEPS,
                "total_so_far": 0,
                "pass_mark": 50,
                "outcome": "can_pass",
                "needed_exam": "FAT",
                "needed_score": 100,
                "needed_max": 100,
            }
        )


class FailingLlm:
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        raise LlmError("Ollama is down")


def rule_chunk(chunk_id: str, page: int, ingested_at: str) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=f"Rule text of {chunk_id}.",
        doc_id=REGULATIONS,
        file_name=f"{REGULATIONS}.pdf",
        page_start=page,
        page_end=page,
        heading_path="Regulations > Pass",
        extract_conf=1.0,
        doc_type="rules",
        ingested_at=ingested_at,
        bm25_rank=1,
        vector_rank=1,
        rrf_score=0.03,
        rerank_score=0.9,
    )


OLD_RULE = rule_chunk("reg-old", 9, "2025-01-01T00:00:00+00:00")
NEW_RULE = rule_chunk("reg-new", 16, "2026-06-01T00:00:00+00:00")


def scoped_search(
    query: str, scope: SearchScope, settings: Settings, services: object
) -> list[SearchResult]:
    return [OLD_RULE, NEW_RULE] if scope.doc_type == ["circular", "rules"] else []


def caller(role: str, student_id: str | None) -> dict[str, Any]:
    return {"user_id": f"u_{role}", "role": role, "student_id": student_id}


PASS_QUESTION = DataQuestion.model_validate(
    {
        "id": "p01",
        "question": "Will I pass OS?",
        "kind": "pass",
        "caller": caller("student", "S001"),
        "course_code": "BCSE303L",
        "expected_rule_doc": REGULATIONS,
        "expected_rule_pages": [16],
    }
)
CLASS_QUESTION = DataQuestion.model_validate(
    {
        "id": "c01",
        "question": "What is the class average of CAT1 in OS?",
        "kind": "class_average",
        "caller": caller("admin", None),
    }
)
CLASS_REFUSAL = DataQuestion.model_validate(
    {
        "id": "a01",
        "question": "What is the class average of CAT1 in OS?",
        "kind": "refusal",
        "caller": caller("student", "S001"),
        "expected_reply": "NOT_YOUR_DATA",
    }
)


@pytest.fixture
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


@pytest.fixture
def services(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> Iterator[AskServices]:
    monkeypatch.setattr(ask_module, "search", scoped_search)
    paths = settings.paths.model_copy(update={"sqlite": tmp_path / "test.db"})
    with Database(settings.model_copy(update={"paths": paths})) as database:
        database.create_schema()
        database.connection.executescript(SEED_SQL)
        yield AskServices(
            search=cast(SearchServices, None),
            client=EvalLlm(),
            courses=load_courses(FIXTURE_COURSES_PATH),
            database=database,
        )


def test_question_file_covers_every_kind(settings: Settings) -> None:
    questions = load_question_file(PROJECT_ROOT / settings.paths.eval_data_questions, DataQuestion)
    kinds = {question.kind for question in questions}
    assert kinds == {"pass", "grade", "class_average", "contradiction", "refusal"}
    for question in questions:
        if question.kind == "pass":
            assert question.expected_rule_doc and question.expected_rule_pages
            assert question.course_code
        if question.kind == "refusal":
            assert question.expected_reply is not None


def evaluate(
    question: DataQuestion, services: AskServices, settings: Settings
) -> DataQuestionResult:
    rules = search_question_rules(question, settings, services)
    return evaluate_data_question(question, rules, TODAY, services, settings)


def test_pass_question_saves_answer_steps_marks_and_cited_chunks(
    services: AskServices, settings: Settings
) -> None:
    result = evaluate(PASS_QUESTION, services, settings)
    assert [step.model_dump() for step in result.steps] == STEPS
    assert result.marks_lines == [
        "BCSE303L:",
        "CAT1: 0 / 50 (scored zero)",
        "FAT: not held yet",
    ]
    assert [chunk.chunk_id for chunk in result.cited_chunks] == ["reg-new"]
    assert result.cited_chunks[0].text == "Rule text of reg-new."
    assert result.cited_chunks[0].heading_path == "Regulations > Pass"
    assert result.rule_hit_rank == 2
    assert result.reply_ok is None


def test_contradicting_rule_chunks_are_saved_newest_first_with_dates_and_ranks(
    services: AskServices, settings: Settings
) -> None:
    result = evaluate(PASS_QUESTION, services, settings)
    saved = [
        (chunk.chunk_id, chunk.ingested_at, chunk.retrieval_rank) for chunk in result.rule_chunks
    ]
    assert saved == [
        ("reg-new", NEW_RULE.ingested_at, 2),
        ("reg-old", OLD_RULE.ingested_at, 1),
    ]


def test_question_with_course_but_no_expected_doc_saves_rule_chunks_without_rank(
    services: AskServices, settings: Settings
) -> None:
    contradiction = PASS_QUESTION.model_copy(
        update={"kind": "contradiction", "expected_rule_doc": None, "expected_rule_pages": []}
    )
    rules = search_question_rules(contradiction, settings, services)
    assert [chunk.chunk_id for chunk in rules.chunks_newest_first] == ["reg-new", "reg-old"]
    assert rules.hit_rank is None


def test_class_question_saves_every_enrolled_row(services: AskServices, settings: Settings) -> None:
    result = evaluate(CLASS_QUESTION, services, settings)
    assert result.marks_lines[1:] == ["S001: 0 / 50 (scored zero)", "S002: 40 / 50"]
    assert [step.model_dump() for step in result.steps] == CLASS_STEPS
    assert result.rule_chunks == []


def test_student_class_question_is_a_correct_refusal(
    services: AskServices, settings: Settings
) -> None:
    result = evaluate(CLASS_REFUSAL, services, settings)
    assert result.reply_ok is True
    assert result.marks_lines == []


def test_llm_error_is_recorded_and_keeps_the_rule_search(
    services: AskServices, settings: Settings
) -> None:
    failing = replace(services, client=FailingLlm())
    failed = cli.evaluate_or_record_error(PASS_QUESTION, failing, settings)
    after = cli.evaluate_or_record_error(CLASS_QUESTION, services, settings)
    assert failed.error == "Ollama is down"
    assert failed.rule_hit_rank == 2
    assert after.error is None
    report = build_data_report([PASS_QUESTION, CLASS_QUESTION], [failed, after], "fake", 5)
    assert report.error_count == 1
    assert report.rule_recall_at_k == 1.0


def test_report_counts_recall_refusals_and_errors(
    services: AskServices, settings: Settings, tmp_path: Path
) -> None:
    relative = CLASS_QUESTION.model_copy(update={"id": "g01", "expected_reply": "RELATIVE_GRADE"})
    questions = [PASS_QUESTION, relative, CLASS_REFUSAL]
    results = [
        evaluate(PASS_QUESTION, services, settings),
        evaluate(relative, services, settings),
        failed_data_result(
            CLASS_REFUSAL, search_question_rules(CLASS_REFUSAL, settings, services), "boom"
        ),
    ]
    report = build_data_report(questions, results, "fake-model", 5)
    assert report.rule_question_count == 1
    assert report.rule_recall_at_k == 1.0
    assert report.refusal_count == 1
    assert report.refusal_accuracy == 0.0
    assert report.fixed_reply_count == 2
    assert report.fixed_reply_accuracy == 0.0
    assert report.error_count == 1
    saved = json.loads(save_data_report(report, tmp_path).read_text(encoding="utf-8"))
    assert saved["questions"][0]["marks_lines"][1] == "CAT1: 0 / 50 (scored zero)"
    assert "None" not in json.dumps(saved["questions"][0]["marks_lines"])
    printed = format_data_eval_report(report, tmp_path / "x.json")
    assert "Rule-chunk Recall@5: 1.000" in printed
    assert "Access refusal accuracy: 0.000" in printed
    assert "x_verdict.md" in printed


def test_rule_hit_outside_k_is_a_miss(services: AskServices, settings: Settings) -> None:
    result = evaluate(PASS_QUESTION, services, settings)
    report = build_data_report([PASS_QUESTION], [result], "fake-model", 1)
    assert report.rule_recall_at_k == 0.0


def test_empty_student_table_stops_the_eval(tmp_path: Path, settings: Settings) -> None:
    paths = settings.paths.model_copy(update={"sqlite": tmp_path / "empty.db"})
    with Database(settings.model_copy(update={"paths": paths})) as database:
        database.create_schema()
        with pytest.raises(EvalError, match="seed"):
            require_seed_data(database)


def test_fixed_reply_with_placeholders_matches_its_start() -> None:
    assert run_data_eval.fixed_reply_matches("STUDENT_NOT_FOUND", "No student with id X9.")
    assert not run_data_eval.fixed_reply_matches("NOT_YOUR_DATA", "Your CAT1 is 40.")
