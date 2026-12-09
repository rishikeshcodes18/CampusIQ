import json
from collections.abc import Iterator
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from src.api.auth import create_user
from src.api.main import create_app
from src.api.routes import ApiState
from src.config import Settings
from src.data.class_tools import get_class_marks
from src.data.db import Database
from src.data.tools import Caller
from src.ingest.courses import load_courses
from src.llm.ask import AskServices
from src.llm.client import ChatMessage
from src.llm.data_text import class_marks_text
from src.llm.prompts import (
    ASK_WHICH_EXAM,
    CANT_ANSWER,
    CLASS_AMBIGUOUS,
    CLASS_NOT_FOUND,
    CLASS_SYSTEM,
    EXAM_NOT_FOUND,
    NOT_YOUR_DATA,
    RULE_MISSING,
)
from src.llm.rewrite import ChatHistory
from src.llm.router import ROUTER_SYSTEM
from src.retrieve.search import SearchServices
from tests.test_routes import FIXTURE_COURSES_PATH, SECRET, SEED_SQL, login, settings

__all__ = ["settings"]

CLASS_SEED_SQL = """
INSERT INTO classes (class_id, dept_id, name) VALUES (2, 1, 'CSE-B');
INSERT INTO students VALUES ('S004', 'Fake Four', 2, 1, '2023');
INSERT INTO students VALUES ('S005', 'Fake Five', 2, 1, '2023');
INSERT INTO students VALUES ('S006', 'Fake Six', 1, 1, '2023');
INSERT INTO students VALUES ('S007', 'Fake Seven', 1, 1, '2023');
INSERT INTO enrollments VALUES ('S004', 'BCSE303L', '2026-WIN', 1);
INSERT INTO enrollments VALUES ('S005', 'BCSE303L', '2026-WIN', 1);
INSERT INTO enrollments VALUES ('S006', 'BCSE303L', '2026-WIN', 1);
INSERT INTO enrollments VALUES ('S006', 'BCSE303L', '2026-WIN', 2);
INSERT INTO marks VALUES ('S004', 1, 1, NULL);
INSERT INTO marks VALUES ('S006', 1, 1, 10);
INSERT INTO marks VALUES ('S006', 1, 2, 30);
"""

ALL_CAT1_LINES = [
    "S001: 41 / 50",
    "S003: 3 / 50",
    "S004: not held yet",
    "S005: not held yet",
    "S006: 30 / 50",
]

ROUTES: dict[str, dict[str, Any]] = {
    "What is the class average of CAT1 in OS?": {
        "intents": ["class_marks"],
        "course": "OS",
        "exam": "CAT1",
    },
    "What is the average of cat1 in OS for CSE-A?": {
        "intents": ["class_marks"],
        "course": "OS",
        "exam": "cat1",
        "class_name": "CSE-A",
    },
    "What is the class average in OS?": {"intents": ["class_marks"], "course": "OS"},
    "How many failed CAT1 in OS?": {
        "intents": ["class_marks", "rules"],
        "course": "OS",
        "exam": "CAT1",
    },
}

ALICE = Caller(user_id="u_alice", role="student", student_id="S001")
ADMIN = Caller(user_id="u_admin", role="admin", student_id=None)


class ClassLlm:
    def __init__(self) -> None:
        self.class_prompts: list[str] = []
        self.other_prompts: list[str] = []
        self.give_steps = True

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if system == ROUTER_SYSTEM:
            return json.dumps(ROUTES[user])
        if "rewrite" in system:
            latest = user.rsplit("Latest message: ", 1)[-1]
            return json.dumps({"stands_alone": True, "question": latest})
        if system == CLASS_SYSTEM:
            self.class_prompts.append(user)
            step = {"label": "Average", "expression": "(41 + 3 + 30) / 3", "result": "24.67"}
            steps = [step] if self.give_steps else []
            return json.dumps({"answer": "The average is 24.67.", "steps": steps})
        self.other_prompts.append(user)
        return json.dumps({"answer": "unexpected", "cited_chunk_ids": []})


@pytest.fixture
def database(settings: Settings) -> Iterator[Database]:
    with Database(settings) as opened:
        opened.create_schema()
        opened.connection.executescript(SEED_SQL + CLASS_SEED_SQL)
        create_user(opened, "u_alice", "alice-pass", "student", "S001")
        create_user(opened, "u_admin", "admin-pass", "admin", None)
        opened.connection.commit()
        yield opened


@pytest.fixture
def llm() -> ClassLlm:
    return ClassLlm()


@pytest.fixture
def client(settings: Settings, database: Database, llm: ClassLlm) -> Iterator[TestClient]:
    services = AskServices(
        search=cast(SearchServices, None),
        client=llm,
        courses=load_courses(FIXTURE_COURSES_PATH),
    )
    state = ApiState(
        settings=settings, jwt_secret=SECRET, ask_services=services, history=ChatHistory(settings)
    )
    with TestClient(create_app(state)) as test_client:
        yield test_client


def ask_as(client: TestClient, user_id: str, password: str, question: str) -> dict[str, Any]:
    headers = login(client, user_id, password)
    response = client.post("/ask", json={"question": question}, headers=headers)
    assert response.status_code == 200
    return response.json()


def test_admin_gets_every_enrolled_row_with_null_kept(database: Database) -> None:
    result = get_class_marks(database, ADMIN, "bcse303l", "cat1")
    assert result.status == "ok"
    assert result.exam is not None and result.exam.name == "CAT1"
    scores = {row.student_id: row.score for row in result.rows}
    assert scores == {"S001": 41, "S003": 3, "S004": None, "S005": None, "S006": 30}
    assert "S007" not in scores


def test_class_filter_keeps_only_that_class(database: Database) -> None:
    result = get_class_marks(database, ADMIN, "BCSE303L", "CAT1", "cse-a")
    assert result.class_name == "CSE-A"
    assert [row.student_id for row in result.rows] == ["S001", "S003", "S006"]


def test_student_caller_gets_not_your_data(database: Database) -> None:
    result = get_class_marks(database, ALICE, "BCSE303L", "CAT1")
    assert (result.status, result.reply, result.rows) == ("not_your_data", NOT_YOUR_DATA, [])


def test_unknown_exam_and_class_give_fixed_replies(database: Database) -> None:
    exam = get_class_marks(database, ADMIN, "BCSE303L", "FAT9")
    assert exam.reply == EXAM_NOT_FOUND.format(
        exam_name="FAT9", course_name="Operating Systems", course_code="BCSE303L"
    )
    group = get_class_marks(database, ADMIN, "BCSE303L", "CAT1", "ECE-Z")
    assert group.reply == CLASS_NOT_FOUND.format(class_name="ECE-Z")


def test_class_text_labels_null_and_zero(database: Database) -> None:
    cat1 = get_class_marks(database, ADMIN, "BCSE303L", "CAT1")
    cat2 = get_class_marks(database, ADMIN, "BCSE303L", "CAT2")
    assert cat1.exam is not None and cat2.exam is not None
    text = class_marks_text(cat1.exam, cat1.rows, cat1.class_name)
    assert text.splitlines()[1:] == ALL_CAT1_LINES
    assert "5 enrolled students" in text
    assert "S003: 0 / 50 (scored zero)" in class_marks_text(cat2.exam, cat2.rows, None)
    assert "None" not in text


def test_admin_class_average_sends_every_row_to_llm(client: TestClient, llm: ClassLlm) -> None:
    body = ask_as(client, "u_admin", "admin-pass", "What is the class average of CAT1 in OS?")
    prompt = llm.class_prompts[-1]
    assert all(line in prompt for line in ALL_CAT1_LINES)
    assert "None" not in prompt
    assert body["answer"] == "Average: (41 + 3 + 30) / 3 = 24.67\nThe average is 24.67."
    assert llm.other_prompts == []


def test_admin_class_question_with_class_name(client: TestClient, llm: ClassLlm) -> None:
    ask_as(client, "u_admin", "admin-pass", "What is the average of cat1 in OS for CSE-A?")
    prompt = llm.class_prompts[-1]
    assert "class CSE-A" in prompt
    assert "S004" not in prompt and "S006: 30 / 50" in prompt


def test_student_asking_class_average_is_refused(client: TestClient, llm: ClassLlm) -> None:
    body = ask_as(client, "u_alice", "alice-pass", "What is the class average of CAT1 in OS?")
    assert body["answer"] == NOT_YOUR_DATA
    assert llm.class_prompts == [] and llm.other_prompts == []


def test_admin_without_exam_is_asked_which(client: TestClient, llm: ClassLlm) -> None:
    body = ask_as(client, "u_admin", "admin-pass", "What is the class average in OS?")
    assert body["answer"] == ASK_WHICH_EXAM
    assert llm.class_prompts == []


def test_exam_name_in_two_semesters_uses_newest_exam(database: Database) -> None:
    database.connection.executescript(
        "INSERT INTO exams VALUES (9, 'BCSE303L', '2026-SUM', 'CAT1', 50, 'held');"
        "INSERT INTO enrollments VALUES ('S007', 'BCSE303L', '2026-SUM', 2);"
        "INSERT INTO marks VALUES ('S007', 9, 2, 28);"
    )
    result = get_class_marks(database, ADMIN, "BCSE303L", "CAT1")
    assert result.exam is not None
    assert (result.exam.exam_id, result.exam.semester) == (9, "2026-SUM")
    assert [(row.student_id, row.score) for row in result.rows] == [("S007", 28)]
    text = class_marks_text(result.exam, result.rows, None)
    assert text.splitlines()[0] == (
        "BCSE303L CAT1, semester 2026-SUM, all classes, 1 enrolled students:"
    )


def test_class_name_in_two_departments_is_ambiguous(database: Database) -> None:
    database.connection.executescript(
        "INSERT INTO departments (dept_id, name) VALUES (2, 'ECE');"
        "INSERT INTO classes (class_id, dept_id, name) VALUES (3, 2, 'CSE-A');"
    )
    result = get_class_marks(database, ADMIN, "BCSE303L", "CAT1", "CSE-A")
    assert (result.status, result.rows) == ("class_ambiguous", [])
    assert result.reply == CLASS_AMBIGUOUS.format(class_name="CSE-A")


def test_class_question_needing_a_rule_gives_rule_missing(
    client: TestClient, llm: ClassLlm
) -> None:
    body = ask_as(client, "u_admin", "admin-pass", "How many failed CAT1 in OS?")
    assert body["answer"] == RULE_MISSING
    assert llm.class_prompts == []


def test_class_answer_without_steps_is_refused(client: TestClient, llm: ClassLlm) -> None:
    llm.give_steps = False
    body = ask_as(client, "u_admin", "admin-pass", "What is the class average of CAT1 in OS?")
    assert body["answer"] == CANT_ANSWER


def test_class_prompt_asks_for_semester_and_count_and_no_rules() -> None:
    assert "semester" in CLASS_SYSTEM and "how many students" in CLASS_SYSTEM
    assert "pass mark, weightage or grade cutoff" in CLASS_SYSTEM
