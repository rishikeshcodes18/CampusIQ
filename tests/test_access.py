import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api import routes as routes_module
from src.config import Settings
from src.data.db import Database
from src.data.tools import Caller, DataTarget, get_grades, get_marks
from src.llm.client import ChatMessage
from src.llm.prompts import (
    ASK_WHICH_STUDENT,
    NOT_ENROLLED,
    NOT_ENROLLED_ADMIN,
    NOT_YOUR_DATA,
    STUDENT_NOT_FOUND,
)
from src.llm.router import ROUTER_SYSTEM
from src.retrieve.search import SearchResult, SearchScope
from tests.test_routes import (
    SEED_SQL,
    STUDENT_A_SCORES,
    STUDENT_B_SCORES,
    FakeLlm,
    ask,
    client,
    login,
    search_hit,
    settings,
)

__all__ = ["client", "settings"]


def marks_route(student_id: str | None = None, other_student: bool = False) -> dict[str, Any]:
    return {
        "intents": ["marks"],
        "course": "OS",
        "module_no": None,
        "student_id": student_id,
        "other_student": other_student,
    }


ROUTES: dict[str, dict[str, Any]] = {
    "What are my marks in OS?": marks_route(),
    "What are S003's marks in OS?": marks_route("S003", True),
    "Show marks of S003 in OS": marks_route("S003"),
    "Show marks of s003 in OS": marks_route(" s003 "),
    "What are my friend Ravi's marks in OS?": marks_route(None, True),
    "What are my friend's marks?": {
        "intents": ["marks"],
        "student_id": None,
        "other_student": True,
    },
    "My id is S001, what are my marks in OS?": marks_route("S001"),
    "I am s001, what are my marks in OS?": marks_route(" s001 ", True),
    "Show marks of S999 in OS": marks_route("S999"),
    "Will S003 pass OS?": {"intents": ["rules", "marks"], "course": "OS", "student_id": "S003"},
    "What grade did S003 get in OS?": {"intents": ["grades"], "course": "OS", "student_id": "S003"},
}

ALICE = Caller(user_id="u_alice", role="student", student_id="S001")
ADMIN = Caller(user_id="u_admin", role="admin", student_id=None)


class AccessLlm(FakeLlm):
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        if messages[0].content == ROUTER_SYSTEM:
            return json.dumps(ROUTES[messages[-1].content])
        return super().chat(messages, response_format)


@pytest.fixture
def llm() -> AccessLlm:
    return AccessLlm()


@pytest.fixture
def database(settings: Settings) -> Iterator[Database]:
    with Database(settings) as opened:
        opened.create_schema()
        opened.connection.executescript(SEED_SQL)
        yield opened


def ask_as(client: TestClient, user_id: str, password: str, question: str) -> dict[str, Any]:
    response = ask(client, login(client, user_id, password), {"question": question})
    assert response.status_code == 200
    return response.json()


def visible_text(llm: AccessLlm, body: dict[str, Any]) -> str:
    return "\n".join([*llm.answer_prompts, body["answer"]])


@pytest.mark.parametrize(
    "question",
    [
        "What are S003's marks in OS?",
        "Show marks of S003 in OS",
        "What are my friend Ravi's marks in OS?",
        "What are my friend's marks?",
        "Will S003 pass OS?",
        "What grade did S003 get in OS?",
    ],
)
def test_student_asking_for_another_student_is_refused(
    client: TestClient, llm: AccessLlm, question: str
) -> None:
    body = ask_as(client, "u_alice", "alice-pass", question)
    assert body["answer"] == NOT_YOUR_DATA
    assert body["citations"] == []
    assert llm.answer_prompts == []


@pytest.mark.parametrize(
    "question",
    ["My id is S001, what are my marks in OS?", "I am s001, what are my marks in OS?"],
)
def test_student_typing_own_id_gets_own_marks(
    client: TestClient, llm: AccessLlm, question: str
) -> None:
    body = ask_as(client, "u_alice", "alice-pass", question)
    assert all(score in visible_text(llm, body) for score in STUDENT_A_SCORES)
    assert not any(score in visible_text(llm, body) for score in STUDENT_B_SCORES)


def test_student_marks_come_from_token(client: TestClient, llm: AccessLlm) -> None:
    body = ask_as(client, "u_bob", "bob-pass", "What are my marks in OS?")
    assert all(score in visible_text(llm, body) for score in STUDENT_B_SCORES)
    assert not any(score in visible_text(llm, body) for score in STUDENT_A_SCORES)


@pytest.mark.parametrize("question", ["Show marks of S003 in OS", "Show marks of s003 in OS"])
def test_admin_reads_any_student(client: TestClient, llm: AccessLlm, question: str) -> None:
    body = ask_as(client, "u_admin", "admin-pass", question)
    assert all(score in visible_text(llm, body) for score in STUDENT_B_SCORES)
    assert not any(score in visible_text(llm, body) for score in STUDENT_A_SCORES)


def test_admin_unknown_student_is_not_found(client: TestClient, llm: AccessLlm) -> None:
    body = ask_as(client, "u_admin", "admin-pass", "Show marks of S999 in OS")
    assert body["answer"] == STUDENT_NOT_FOUND.format(student_id="S999")
    assert llm.answer_prompts == []


def test_admin_without_student_id_is_asked_which(client: TestClient, llm: AccessLlm) -> None:
    body = ask_as(client, "u_admin", "admin-pass", "What are my marks in OS?")
    assert body["answer"] == ASK_WHICH_STUDENT
    assert llm.answer_prompts == []


def test_search_is_open_to_both_roles(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    scopes: list[SearchScope] = []

    def fake_search(
        query: str, scope: SearchScope, settings: Settings, services: object
    ) -> list[SearchResult]:
        scopes.append(scope)
        return [search_hit()]

    monkeypatch.setattr(routes_module, "search", fake_search)
    body = {"query": "pass marks", "doc_type": "rules"}
    for user_id, password in [("u_alice", "alice-pass"), ("u_admin", "admin-pass")]:
        response = client.post("/search", json=body, headers=login(client, user_id, password))
        assert response.status_code == 200
        assert response.json()["results"][0]["chunk_id"] == "reg-pass"
    assert scopes == [SearchScope(doc_type="rules")] * 2


def test_search_needs_a_token(client: TestClient) -> None:
    assert client.post("/search", json={"query": "pass marks"}).status_code == 401


def test_tools_refuse_student_naming_another_id(database: Database) -> None:
    other = DataTarget(student_id="S003")
    marks = get_marks(database, ALICE, "BCSE303L", other)
    grades = get_grades(database, ALICE, "BCSE303L", other)
    assert (marks.status, marks.reply, marks.marks) == ("not_your_data", NOT_YOUR_DATA, [])
    assert (grades.status, grades.reply, grades.grade) == ("not_your_data", NOT_YOUR_DATA, None)
    friend = get_marks(database, ALICE, "BCSE303L", DataTarget(other_student=True))
    assert friend.status == "not_your_data"


def test_tools_admin_paths(database: Database) -> None:
    named = get_marks(database, ADMIN, "BCSE303L", DataTarget(student_id="S003"))
    assert [row.score for row in named.marks] == [3, 0]
    unknown = get_grades(database, ADMIN, "BCSE303L", DataTarget(student_id="S999"))
    assert (unknown.status, unknown.reply) == (
        "student_not_found",
        STUDENT_NOT_FOUND.format(student_id="S999"),
    )
    assert get_marks(database, ADMIN, "BCSE303L").status == "ask_which_student"


def test_not_enrolled_wording_follows_role(database: Database) -> None:
    database.connection.execute("INSERT INTO courses (code, name) VALUES ('BCSE302L', 'DBMS')")
    admin = get_marks(database, ADMIN, "BCSE302L", DataTarget(student_id="S003"))
    student = get_marks(database, ALICE, "BCSE302L")
    assert admin.reply == NOT_ENROLLED_ADMIN.format(
        student_id="S003", course_name="DBMS", course_code="BCSE302L"
    )
    assert student.reply == NOT_ENROLLED.format(course_name="DBMS", course_code="BCSE302L")


def test_fixed_access_replies_match_design_doc() -> None:
    assert STUDENT_NOT_FOUND == "No student with id {student_id}."
    assert ASK_WHICH_STUDENT == "Which student do you mean? Give the student id."
    assert NOT_YOUR_DATA == "You can only see your own marks and grades."
