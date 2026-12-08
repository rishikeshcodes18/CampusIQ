import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest

from src.config import Settings, load_settings
from src.data.db import Database
from src.data.tools import Caller
from src.ingest.courses import load_courses
from src.llm import ask as ask_module
from src.llm.ask import AskReply, AskServices, answer_question
from src.llm.client import ChatMessage
from src.llm.prompts import (
    ANSWER_SYSTEM,
    CALC_SYSTEM,
    CANT_ANSWER,
    PASS_SYSTEM,
    RECORDED_GRADE,
    RELATIVE_GRADE,
    RULE_MISSING,
)
from src.llm.router import ROUTER_SYSTEM
from src.retrieve.search import SearchResult, SearchScope, SearchServices

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = Path(__file__).resolve().parent / "fixtures" / "courses.json"
TODAY = date(2026, 12, 8)

SEED_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S003', 'Fake Three', 1, 1, '2023');
INSERT INTO courses (code, name, grading_type, course_type)
    VALUES ('BCSE303L', 'Operating Systems', NULL, 'theory');
INSERT INTO courses (code, name, grading_type, course_type)
    VALUES ('BCSE302L', 'Database Systems', 'relative', 'theory');
INSERT INTO exams VALUES (1, 'BCSE303L', '2026-WIN', 'CAT1', 50, 'held');
INSERT INTO exams VALUES (2, 'BCSE303L', '2026-WIN', 'CAT2', 50, 'held');
INSERT INTO exams VALUES (3, 'BCSE303L', '2026-WIN', 'FAT', 100, 'scheduled');
INSERT INTO exams VALUES (4, 'BCSE302L', '2026-WIN', 'CAT1', 50, 'held');
INSERT INTO enrollments VALUES ('S003', 'BCSE303L', '2026-WIN', 1);
INSERT INTO enrollments VALUES ('S003', 'BCSE302L', '2026-WIN', 1);
INSERT INTO marks VALUES ('S003', 1, 1, 0);
INSERT INTO marks VALUES ('S003', 2, 1, 30);
INSERT INTO marks VALUES ('S003', 3, 1, NULL);
INSERT INTO marks VALUES ('S003', 4, 1, 40);
INSERT INTO exams VALUES (7, 'BCSE302L', '2026-WIN', 'FAT', 100, 'scheduled');
INSERT INTO marks VALUES ('S003', 7, 1, NULL);
INSERT INTO courses (code, name, grading_type, course_type)
    VALUES ('BCSE303P', 'Operating Systems Lab', 'absolute', 'lab');
INSERT INTO exams VALUES (5, 'BCSE303P', '2025-FALL', 'LAB', 50, 'held');
INSERT INTO enrollments VALUES ('S003', 'BCSE303P', '2025-FALL', 1);
INSERT INTO marks VALUES ('S003', 5, 1, 40);
INSERT INTO grades VALUES ('S003', 'BCSE303P', '2025-FALL', 1, 'C', NULL);
"""

ROUTES: dict[str, dict[str, Any]] = {
    "Will I pass OS?": {"intents": ["rules", "marks"], "course": "OS"},
    "What grade will I get in DBMS?": {"intents": ["grades"], "course": "DBMS"},
    "What grade will I get in OS?": {"intents": ["grades"], "course": "OS"},
    "Will I pass OS and what grade can I get?": {
        "intents": ["rules", "marks", "grades"],
        "course": "OS",
    },
    "Will I pass DBMS and what grade can I get?": {
        "intents": ["rules", "marks", "grades"],
        "course": "DBMS",
    },
    "Will I pass OS and when is FAT?": {"intents": ["rules", "calendar", "marks"], "course": "OS"},
    "Will I pass OS lab?": {"intents": ["rules", "marks"], "course": "OS lab"},
    "Will S003 pass OS?": {"intents": ["rules", "marks"], "course": "OS", "student_id": "S003"},
    "Will S003 pass OS lab?": {
        "intents": ["rules", "marks"],
        "course": "OS lab",
        "student_id": "S003",
    },
    "Will I pass OS lab and what grade did I get?": {
        "intents": ["rules", "marks", "grades"],
        "course": "OS lab",
    },
    "Will I pass OS lab and when is FAT?": {
        "intents": ["rules", "calendar", "marks"],
        "course": "OS lab",
    },
}
CALENDAR_ANSWER = {"answer": "FAT starts on 2026-12-20.", "cited_chunk_ids": ["cal-fat"]}
ADMIN = Caller(user_id="u_admin", role="admin", student_id=None)
RETAKE_SQL = """
INSERT INTO exams VALUES (6, 'BCSE303P', '2026-WIN', 'LAB', 50, 'held');
INSERT INTO enrollments VALUES ('S003', 'BCSE303P', '2026-WIN', 2);
INSERT INTO marks VALUES ('S003', 6, 2, 20);
UPDATE grades SET grade = 'F' WHERE course_code = 'BCSE303P';
"""

STUDENT = Caller(user_id="u3", role="student", student_id="S003")
STEPS = [
    {"label": "CAT1 scaled", "expression": "0 / 50 * 25", "result": "0"},
    {"label": "CAT2 scaled", "expression": "30 / 50 * 25", "result": "15"},
    {"label": "Total so far", "expression": "0 + 15", "result": "15"},
    {"label": "Pass check", "expression": "15 >= 50", "result": "false"},
    {"label": "FAT needed", "expression": "(50 - 15) / 50 * 100", "result": "70"},
]
PASS_FIELDS = {
    "total_so_far": 15,
    "pass_mark": 50,
    "outcome": "can_pass",
    "needed_exam": "FAT",
    "needed_score": 70,
    "needed_max": 100,
}
NULL_PASS_FIELDS = dict.fromkeys(PASS_FIELDS)
GRADE_STEPS = [*STEPS[:3], {"label": "Grade band", "expression": "0 <= 15 < 50", "result": "true"}]
PASS_SENTENCE = "Yes, you can still pass if you score at least 70 / 100 in the FAT."
WORKED_TEXT = "\n".join(
    [
        *(f"{step['label']}: {step['expression']} = {step['result']}" for step in STEPS),
        PASS_SENTENCE,
    ]
)


def grade_reply(**overrides: Any) -> dict[str, Any]:
    reply = {
        "answer": "Likely grade F.",
        "cited_chunk_ids": ["reg-new"],
        "rule_found": True,
        "grading_type": "absolute",
        "steps": GRADE_STEPS,
    }
    return {**reply, **overrides}


def calc_reply(**overrides: Any) -> dict[str, Any]:
    reply = grade_reply(answer="You need 70 in FAT to pass.", steps=STEPS)
    return {**reply, **PASS_FIELDS, **overrides}


class FakeLlm:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.calc_prompts: list[str] = []
        self.answer_prompts: list[str] = []
        self.last_calc_messages: list[ChatMessage] = []

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if system == ROUTER_SYSTEM:
            return json.dumps(ROUTES[user])
        if system.startswith(ANSWER_SYSTEM):
            self.answer_prompts.append(messages[1].content)
            return json.dumps(CALENDAR_ANSWER)
        assert system in (CALC_SYSTEM, PASS_SYSTEM)
        self.calc_prompts.append(messages[1].content)
        self.last_calc_messages = messages
        return json.dumps(self.reply)


def rule_chunk(chunk_id: str, text: str, ingested_at: str) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        doc_id=chunk_id,
        file_name=f"{chunk_id}.pdf",
        page_start=5,
        page_end=5,
        heading_path="Regulations > Pass",
        extract_conf=1.0,
        ingested_at=ingested_at,
        bm25_rank=1,
        vector_rank=1,
        rrf_score=0.03,
        rerank_score=0.9,
    )


OLD_RULE = rule_chunk("reg-old", "Pass needs 40 total.", "2025-01-01T00:00:00+00:00")
NEW_RULE = rule_chunk("reg-new", "Pass needs 50 total.", "2026-06-01T00:00:00+00:00")
CALENDAR = rule_chunk("cal-fat", "FAT starts on 2026-12-20.", "2026-07-01T00:00:00+00:00")


class ScopedSearch:
    def __init__(self, rule_chunks: list[SearchResult]) -> None:
        self.rule_chunks = rule_chunks
        self.scopes: list[SearchScope] = []
        self.searches: list[tuple[str, SearchScope]] = []

    def __call__(
        self, query: str, scope: SearchScope, settings: Settings, services: object
    ) -> list[SearchResult]:
        self.scopes.append(scope)
        self.searches.append((query, scope))
        if isinstance(scope.doc_type, list) and "calendar" in scope.doc_type:
            return [CALENDAR]
        return self.rule_chunks if scope.doc_type == ["circular", "rules"] else []


@pytest.fixture
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


@pytest.fixture
def database(tmp_path: Path, settings: Settings) -> Iterator[Database]:
    paths = settings.paths.model_copy(update={"sqlite": tmp_path / "test.db"})
    with Database(settings.model_copy(update={"paths": paths})) as opened:
        opened.create_schema()
        opened.connection.executescript(SEED_SQL)
        yield opened


def ask(
    question: str,
    llm: FakeLlm,
    found: ScopedSearch,
    database: Database,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caller: Caller = STUDENT,
) -> AskReply:
    monkeypatch.setattr(ask_module, "search", found)
    services = AskServices(
        search=cast(SearchServices, None),
        client=llm,
        courses=load_courses(FIXTURE_COURSES_PATH),
        database=database,
    )
    return answer_question(question, [], TODAY, services, settings, caller)


def test_pass_question_cites_rule_chunk_and_returns_steps(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    reply = ask("Will I pass OS?", llm, found, database, settings, monkeypatch)
    assert reply.answer.answered
    assert reply.answer.cited_chunk_ids == ["reg-new"]
    assert [source.chunk_id for source in reply.sources] == ["reg-new"]
    assert [step.model_dump() for step in reply.answer.steps] == STEPS
    assert "attendance_not_checked" in reply.answer.warnings
    rule_scope = SearchScope(doc_type=["circular", "rules"])
    syllabus_scope = SearchScope(doc_type="syllabus", course_code="BCSE303L")
    retrieve = settings.retrieve
    assert found.searches == [
        ("Will I pass OS?", rule_scope),
        *((query, rule_scope) for query in retrieve.rule_queries),
        ("Will I pass OS?", syllabus_scope),
        (retrieve.rule_syllabus_query, syllabus_scope),
    ]


def test_marks_reach_prompt_as_labelled_lines(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    ask("Will I pass OS?", llm, found, database, settings, monkeypatch)
    prompt = llm.calc_prompts[0]
    assert "CAT1: 0 / 50 (scored zero)" in prompt
    assert "CAT2: 30 / 50" in prompt
    assert "FAT: not held yet" in prompt
    assert "None" not in prompt


def test_no_rule_chunk_gives_rule_missing_without_llm_call(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([])
    reply = ask("Will I pass OS?", llm, found, database, settings, monkeypatch)
    assert (reply.answer.text, reply.answer.answered) == (RULE_MISSING, False)
    assert llm.calc_prompts == []


def test_model_without_rule_gives_rule_missing(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLlm(
        calc_reply(
            rule_found=False,
            grading_type="unknown",
            cited_chunk_ids=[],
            steps=[],
            **NULL_PASS_FIELDS,
        )
    )
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert (reply.answer.text, reply.answer.answered) == (RULE_MISSING, False)


def test_rule_found_without_citation_is_rejected(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLlm(calc_reply(cited_chunk_ids=[]))
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert reply.answer.text == CANT_ANSWER
    assert len(llm.calc_prompts) == 2


def test_graded_course_returns_recorded_grade_without_math(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    reply = ask("Will I pass OS lab?", llm, found, database, settings, monkeypatch)
    assert reply.answer.text == GRADED_LAB
    assert reply.answer.steps == []
    assert llm.calc_prompts == []
    assert found.searches == []


GRADED_LAB = RECORDED_GRADE.format(course_code="BCSE303P", semester="2025-FALL", grade="C")


def test_admin_gets_recorded_grade_of_named_student(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    reply = ask("Will S003 pass OS lab?", llm, found, database, settings, monkeypatch, ADMIN)
    assert reply.answer.text == GRADED_LAB
    assert llm.calc_prompts == []


def test_pass_and_grade_on_graded_course_give_grade_once(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    question = "Will I pass OS lab and what grade did I get?"
    reply = ask(question, llm, found, database, settings, monkeypatch)
    assert reply.answer.text == GRADED_LAB
    assert llm.calc_prompts == llm.answer_prompts == []
    assert found.searches == []


def test_graded_course_with_calendar_gives_grade_to_llm_as_fact(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    question = "Will I pass OS lab and when is FAT?"
    reply = ask(question, llm, found, database, settings, monkeypatch)
    assert reply.answer.text == CALENDAR_ANSWER["answer"]
    assert llm.calc_prompts == []
    assert '"status": "graded"' in llm.answer_prompts[0]
    assert '"grade": "C"' in llm.answer_prompts[0]


def test_retake_after_fail_still_runs_pass_math(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.connection.executescript(RETAKE_SQL)
    all_held = {**NULL_PASS_FIELDS, "total_so_far": 15, "pass_mark": 50, "outcome": "failed"}
    llm, found = FakeLlm(calc_reply(**all_held)), ScopedSearch([NEW_RULE])
    reply = ask("Will I pass OS lab?", llm, found, database, settings, monkeypatch)
    assert reply.answer.text.endswith(
        "No, you have not passed. Your total is 15 and the pass mark is 50."
    )
    assert "LAB: 20 / 50" in llm.calc_prompts[0]
    assert "Recorded grade" not in reply.answer.text


def test_steps_without_comparison_are_rejected_with_reason(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_sum = [{"label": "Total", "expression": "29.5 + 31.5 + 21.5 + 56.5", "result": "139"}]
    llm = FakeLlm(calc_reply(steps=raw_sum, answer="No"))
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert reply.answer.text == CANT_ANSWER
    assert len(llm.calc_prompts) == 2
    assert "compare the total with a rule value" in llm.last_calc_messages[-1].content


def test_arrow_is_not_a_comparison(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    arrow = [{"label": "CAT1 scaled", "expression": "29.5 / 50 x 30 -> 17.7", "result": "17.7"}]
    llm = FakeLlm(calc_reply(steps=arrow))
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert reply.answer.text == CANT_ANSWER


def test_missing_rule_with_steps_still_gives_rule_missing(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = [{"label": "Total", "expression": "0 + 30", "result": "30"}]
    llm = FakeLlm(
        calc_reply(rule_found=False, grading_type="unknown", cited_chunk_ids=[], steps=steps)
    )
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert reply.answer.text == RULE_MISSING
    assert len(llm.calc_prompts) == 1


def test_grade_band_step_counts_as_comparison(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    band = [{"label": "Grade band", "expression": "70 <= 72.4 < 80", "result": "true"}]
    llm = FakeLlm(grade_reply(steps=band, answer="Likely grade B."))
    found = ScopedSearch([NEW_RULE])
    reply = ask("What grade will I get in OS?", llm, found, database, settings, monkeypatch)
    assert reply.answer.text == "Grade band: 70 <= 72.4 < 80 = true\nLikely grade B."
    assert len(llm.calc_prompts) == 1


def test_retry_reason_names_the_field(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    incomplete = calc_reply()
    del incomplete["grading_type"]
    llm = FakeLlm(incomplete)
    ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert "grading_type: Field required" in llm.last_calc_messages[-1].content


def test_relative_grade_from_chunks_gives_relative_grade(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLlm(grade_reply(grading_type="relative", answer="Likely grade A."))
    found = ScopedSearch([NEW_RULE])
    reply = ask("What grade will I get in OS?", llm, found, database, settings, monkeypatch)
    assert reply.answer.text == RELATIVE_GRADE
    assert reply.answer.steps == []
    assert len(llm.calc_prompts) == 1


def test_relative_grade_from_chunks_keeps_pass_check(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLlm(calc_reply(grading_type="relative"))
    found = ScopedSearch([NEW_RULE])
    question = "Will I pass OS and what grade can I get?"
    reply = ask(question, llm, found, database, settings, monkeypatch)
    assert reply.answer.text == f"{RELATIVE_GRADE}\n\n{WORKED_TEXT}"
    assert len(reply.answer.steps) == len(STEPS)
    assert llm.calc_prompts[0].count("CAT2: 30 / 50") == 1


def test_relative_grade_from_chunks_wins_over_missing_rule(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    grade_json = grade_reply(grading_type="relative", rule_found=False, steps=[])
    pass_json = {**grade_json, **NULL_PASS_FIELDS}
    found = ScopedSearch([NEW_RULE])
    question = "What grade will I get in OS?"
    reply = ask(question, FakeLlm(grade_json), found, database, settings, monkeypatch)
    assert reply.answer.text == RELATIVE_GRADE
    both = "Will I pass OS and what grade can I get?"
    reply = ask(both, FakeLlm(pass_json), found, database, settings, monkeypatch)
    assert reply.answer.text == f"{RELATIVE_GRADE}\n\n{RULE_MISSING}"


def test_relative_grading_without_citation_is_rejected(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLlm(grade_reply(grading_type="relative", rule_found=False, cited_chunk_ids=[]))
    found = ScopedSearch([NEW_RULE])
    reply = ask("What grade will I get in OS?", llm, found, database, settings, monkeypatch)
    assert reply.answer.text == CANT_ANSWER


def test_relative_course_in_table_never_predicts_grade(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLlm(calc_reply(grading_type="unknown", answer="Absolute: A. Relative: unknown."))
    found = ScopedSearch([NEW_RULE])
    reply = ask("What grade will I get in DBMS?", llm, found, database, settings, monkeypatch)
    assert reply.answer.text == RELATIVE_GRADE
    assert llm.calc_prompts == []


def test_relative_course_in_table_keeps_pass_check(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    question = "Will I pass DBMS and what grade can I get?"
    llm = FakeLlm(calc_reply(grading_type="unknown"))
    reply = ask(question, llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert reply.answer.text == f"{RELATIVE_GRADE}\n\n{WORKED_TEXT}"
    missing = FakeLlm(
        calc_reply(grading_type="unknown", rule_found=False, cited_chunk_ids=[], **NULL_PASS_FIELDS)
    )
    reply = ask(question, missing, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert reply.answer.text == f"{RELATIVE_GRADE}\n\n{RULE_MISSING}"
    reply = ask(question, FakeLlm(calc_reply()), ScopedSearch([]), database, settings, monkeypatch)
    assert reply.answer.text == f"{RELATIVE_GRADE}\n\n{RULE_MISSING}"


def test_pass_answer_text_shows_each_step(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    reply = ask("Will I pass OS?", llm, found, database, settings, monkeypatch)
    assert reply.answer.text == WORKED_TEXT
    assert llm.last_calc_messages[0].content == PASS_SYSTEM


def test_pass_and_grade_question_adds_grade_answer_after_pass_sentence(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply(answer="Likely grade F.")), ScopedSearch([NEW_RULE])
    question = "Will I pass OS and what grade can I get?"
    reply = ask(question, llm, found, database, settings, monkeypatch)
    assert reply.answer.text == f"{WORKED_TEXT}\nLikely grade F."


def test_grade_only_question_uses_calc_prompt_without_pass_fields(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(grade_reply()), ScopedSearch([NEW_RULE])
    reply = ask("What grade will I get in OS?", llm, found, database, settings, monkeypatch)
    assert llm.last_calc_messages[0].content == CALC_SYSTEM
    assert reply.answer.text.endswith("Grade band: 0 <= 15 < 50 = true\nLikely grade F.")


def test_other_document_intents_are_searched_too(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    ask("Will I pass OS and when is FAT?", llm, found, database, settings, monkeypatch)
    assert SearchScope(doc_type=["calendar", "circular"]) in found.scopes
    assert len(found.scopes) == len(settings.retrieve.rule_queries) + 4
    assert "chunk_id='cal-fat'" in llm.calc_prompts[0]


def test_each_rule_search_keeps_only_rule_keep_per_query_chunks(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    many = [
        rule_chunk(f"reg-{index}", "Pass rule.", "2026-06-01T00:00:00+00:00") for index in range(6)
    ]
    llm = FakeLlm(calc_reply(cited_chunk_ids=["reg-0"]))
    ask("Will I pass OS?", llm, ScopedSearch(many), database, settings, monkeypatch)
    keep = settings.retrieve.rule_keep_per_query
    sent_ids = {
        f"reg-{index}" for index in range(6) if f"chunk_id='reg-{index}'" in llm.calc_prompts[0]
    }
    assert sent_ids == {f"reg-{index}" for index in range(keep)}


def test_contradicting_chunks_reach_prompt_newest_first_with_dates(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([OLD_RULE, NEW_RULE])
    ask("Will I pass OS?", llm, found, database, settings, monkeypatch)
    prompt = llm.calc_prompts[0]
    assert prompt.index("chunk_id='reg-new'") < prompt.index("chunk_id='reg-old'")
    assert "ingested='2026-06-01T00:00:00+00:00'" in prompt
    assert "ingested='2025-01-01T00:00:00+00:00'" in prompt


def test_admin_pass_sentence_names_the_student(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm, found = FakeLlm(calc_reply()), ScopedSearch([NEW_RULE])
    reply = ask("Will S003 pass OS?", llm, found, database, settings, monkeypatch, ADMIN)
    assert reply.answer.text.endswith("Yes, S003 can still pass with at least 70 / 100 in the FAT.")


def test_passed_while_an_exam_is_not_held_is_rejected(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    passed = {**NULL_PASS_FIELDS, "total_so_far": 15, "pass_mark": 50, "outcome": "passed"}
    llm = FakeLlm(calc_reply(**passed))
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert reply.answer.text == CANT_ANSWER
    assert "FAT not held yet: use can_pass or cannot_pass" in llm.last_calc_messages[-1].content
