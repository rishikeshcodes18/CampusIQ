import json
import re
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
from src.llm.answer import DataResult, LlmDataAnswer, generate_answer
from src.llm.ask import AskReply, AskServices, answer_question
from src.llm.client import ChatMessage
from src.llm.prompts import (
    ASK_WHICH_COURSE,
    NOT_ENROLLED,
    RECORDED_GRADE,
    RULE_MISSING,
)
from src.llm.router import ROUTER_SYSTEM, Route, data_tools
from src.retrieve.search import SearchResult, SearchScope, SearchServices

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = Path(__file__).resolve().parent / "fixtures" / "courses.json"
TODAY = date(2026, 12, 8)

SEED_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S001', 'Fake One', 1, 1, '2023');
INSERT INTO students VALUES ('S003', 'Fake Three', 1, 1, '2023');
INSERT INTO courses (code, name, grading_type, course_type)
    VALUES ('BCSE303L', 'Operating Systems', 'absolute', 'theory');
INSERT INTO courses (code, name, grading_type, course_type)
    VALUES ('BCSE302L', 'Database Systems', 'relative', 'theory');
INSERT INTO exams VALUES (1, 'BCSE303L', '2026-WIN', 'CAT1', 50, 'held');
INSERT INTO exams VALUES (2, 'BCSE303L', '2026-WIN', 'CAT2', 50, 'held');
INSERT INTO exams VALUES (3, 'BCSE303L', '2026-WIN', 'FAT', 100, 'scheduled');
INSERT INTO exams VALUES (4, 'BCSE302L', '2026-WIN', 'CAT1', 50, 'held');
INSERT INTO exams VALUES (5, 'BCSE302L', '2026-WIN', 'FAT', 100, 'scheduled');
INSERT INTO enrollments VALUES ('S001', 'BCSE303L', '2026-WIN', 1);
INSERT INTO enrollments VALUES ('S003', 'BCSE303L', '2026-WIN', 1);
INSERT INTO enrollments VALUES ('S001', 'BCSE302L', '2026-WIN', 1);
INSERT INTO marks VALUES ('S001', 1, 1, 25);
INSERT INTO marks VALUES ('S001', 2, 1, 30);
INSERT INTO marks VALUES ('S001', 3, 1, NULL);
INSERT INTO marks VALUES ('S003', 1, 1, 0);
INSERT INTO marks VALUES ('S003', 2, 1, 2);
INSERT INTO marks VALUES ('S003', 3, 1, NULL);
INSERT INTO marks VALUES ('S001', 4, 1, 25);
INSERT INTO marks VALUES ('S001', 5, 1, NULL);
INSERT INTO grades VALUES ('S003', 'BCSE303L', '2026-WIN', 1, 'B', 8);
"""

ROUTES: dict[str, dict[str, Any]] = {
    "Will I pass OS?": {"intents": ["rules", "marks"], "course": "OS", "module_no": None},
    "What are my marks in OS?": {"intents": ["marks"], "course": "OS", "module_no": None},
    "What grade will I get in DBMS?": {"intents": ["grades"], "course": "DBMS", "module_no": None},
    "What is my grade in OS?": {"intents": ["grades"], "course": "OS", "module_no": None},
    "What are my marks in DBMS?": {"intents": ["marks"], "course": "DBMS", "module_no": None},
    "Will I pass?": {"intents": ["rules", "marks"], "course": None, "module_no": None},
    "Will I pass OS and what grade can I get?": {
        "intents": ["rules", "marks", "grades"],
        "course": "OS",
        "module_no": None,
    },
}

STUDENT_ONE = Caller(user_id="u1", role="student", student_id="S001")
STUDENT_THREE = Caller(user_id="u3", role="student", student_id="S003")


class FakeLlm:
    def __init__(self) -> None:
        self.answer_prompts: list[str] = []

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if system == ROUTER_SYSTEM:
            return json.dumps(ROUTES[user])
        self.answer_prompts.append(user)
        cited = re.findall(r"chunk_id='([^']+)'", user)[:1]
        return json.dumps({"answer": "You need 42.5 marks in FAT.", "cited_chunk_ids": cited})


class RecordingSearch:
    def __init__(self) -> None:
        self.scopes: list[SearchScope] = []

    def __call__(
        self, query: str, scope: SearchScope, settings: Settings, services: object
    ) -> list[SearchResult]:
        self.scopes.append(scope)
        return [pass_rule_chunk()]


def pass_rule_chunk() -> SearchResult:
    return SearchResult(
        chunk_id="reg-pass",
        text="A student passes with 50 total and at least 40 percent in FAT.",
        doc_id="reg",
        file_name="regulations.pdf",
        page_start=5,
        page_end=5,
        heading_path="Regulations > Pass",
        extract_conf=1.0,
        bm25_rank=1,
        vector_rank=1,
        rrf_score=0.03,
        rerank_score=0.9,
    )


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


@pytest.fixture
def recording_search(monkeypatch: pytest.MonkeyPatch) -> RecordingSearch:
    recorder = RecordingSearch()
    monkeypatch.setattr(ask_module, "search", recorder)
    return recorder


def ask(
    question: str, caller: Caller, database: Database, llm: FakeLlm, settings: Settings
) -> AskReply:
    services = AskServices(
        search=cast(SearchServices, None),
        client=llm,
        courses=load_courses(FIXTURE_COURSES_PATH),
        database=database,
    )
    return answer_question(question, [], TODAY, services, settings, caller)


def make_route(intents: list[str]) -> Route:
    return Route(intents=intents, course_code="X", module_no=None, needs_data=True, reply=None)


def test_data_tools_follow_intents() -> None:
    assert data_tools(make_route(["rules", "marks"])) == ["pass_check"]
    assert data_tools(make_route(["marks"])) == ["marks"]
    assert data_tools(make_route(["grades"])) == ["grade_outlook"]
    assert data_tools(make_route(["rules", "marks", "grades"])) == ["pass_check", "grade_outlook"]
    assert data_tools(make_route(["syllabus"])) == []


def test_rule_missing_text_is_exact() -> None:
    assert RULE_MISSING == "I can't compute this. The rule was not found in the college documents."


def test_recorded_grade_is_returned_as_is(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    llm = FakeLlm()
    reply = ask("What is my grade in OS?", STUDENT_THREE, database, llm, settings)
    expected = RECORDED_GRADE.format(
        course_code="BCSE303L", semester="2026-WIN", grade="B (grade points 8)"
    )
    assert reply.answer.text == expected
    assert llm.answer_prompts == []
    assert recording_search.scopes == []


def test_marks_only_question_needs_no_chunk_and_no_search(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    llm = FakeLlm()
    reply = ask("What are my marks in OS?", STUDENT_ONE, database, llm, settings)
    assert recording_search.scopes == []
    assert llm.answer_prompts == []
    assert "not held yet" in reply.answer.text
    assert reply.answer.text.startswith("Marks in BCSE303L:")
    assert reply.answer.answered and reply.answer.cited_chunk_ids == []


def test_data_question_without_course_asks_which_course(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    llm = FakeLlm()
    reply = ask("Will I pass?", STUDENT_ONE, database, llm, settings)
    assert (reply.answer.text, reply.answer.answered) == (ASK_WHICH_COURSE, False)
    assert (recording_search.scopes, llm.answer_prompts) == ([], [])


def test_not_enrolled_gives_fixed_reply(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    llm = FakeLlm()
    reply = ask("What are my marks in DBMS?", STUDENT_THREE, database, llm, settings)
    expected = NOT_ENROLLED.format(course_name="Database Systems", course_code="BCSE302L")
    assert reply.answer.text == expected
    assert (recording_search.scopes, llm.answer_prompts) == ([], [])


def test_data_answer_still_rejects_unknown_chunk_id(settings: Settings) -> None:
    bad = json.dumps({"answer": "x", "cited_chunk_ids": ["ghost"]})

    class GhostLlm:
        def chat(
            self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
        ) -> str:
            assert response_format == LlmDataAnswer.model_json_schema()
            return bad

    data = [DataResult(tool="marks", course_code="BCSE303L", facts={"marks": []})]
    result = generate_answer("q", [pass_rule_chunk()], TODAY, GhostLlm(), settings, data=data)
    assert not result.answered
