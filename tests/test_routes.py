import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import jwt
import pytest
from fastapi.testclient import TestClient

from src.api.auth import create_access_token, create_user
from src.api.main import create_app
from src.api.routes import ApiState
from src.config import Settings, load_settings
from src.data.db import Database
from src.data.tools import Caller
from src.ingest.courses import load_courses
from src.llm.ask import AskServices
from src.llm.client import ChatMessage
from src.llm.rewrite import ChatHistory
from src.llm.router import ROUTER_SYSTEM
from src.retrieve.search import SearchResult, SearchServices

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = Path(__file__).resolve().parent / "fixtures" / "courses.json"
SECRET = "test-secret-that-is-long-enough-for-hs256"

SEED_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S001', 'Fake One', 1, 1, '2023');
INSERT INTO students VALUES ('S003', 'Fake Three', 1, 1, '2023');
INSERT INTO courses (code, name, grading_type, course_type)
    VALUES ('BCSE303L', 'Operating Systems', 'absolute', 'theory');
INSERT INTO exams VALUES (1, 'BCSE303L', '2026-WIN', 'CAT1', 50, 'held');
INSERT INTO exams VALUES (2, 'BCSE303L', '2026-WIN', 'CAT2', 50, 'held');
INSERT INTO enrollments VALUES ('S001', 'BCSE303L', '2026-WIN', 1);
INSERT INTO enrollments VALUES ('S003', 'BCSE303L', '2026-WIN', 1);
INSERT INTO marks VALUES ('S001', 1, 1, 41);
INSERT INTO marks VALUES ('S001', 2, 1, 37);
INSERT INTO marks VALUES ('S003', 1, 1, 3);
INSERT INTO marks VALUES ('S003', 2, 1, 0);
"""

ROUTES: dict[str, dict[str, Any]] = {
    "What are my marks in OS?": {"intents": ["marks"], "course": "OS", "module_no": None},
}
STUDENT_A_SCORES = ('"score": 41.0', '"score": 37.0')
STUDENT_B_SCORES = ('"score": 3.0', '"score": 0.0')


class FakeLlm:
    def __init__(self) -> None:
        self.answer_prompts: list[str] = []

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if system == ROUTER_SYSTEM:
            return json.dumps(ROUTES[user])
        if messages[0].role == "system" and "rewrite" in system:
            return json.dumps({"question": user.rsplit("Latest message: ", 1)[-1]})
        self.answer_prompts.append(user)
        return json.dumps({"answer": "Here are your marks.", "cited_chunk_ids": []})


def search_hit() -> SearchResult:
    return SearchResult(
        chunk_id="reg-pass",
        text="A student passes with 50 total.",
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
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(update={"sqlite": tmp_path / "test.db"})
    return base.model_copy(update={"paths": paths})


@pytest.fixture
def llm() -> FakeLlm:
    return FakeLlm()


@pytest.fixture
def client(settings: Settings, llm: FakeLlm) -> Iterator[TestClient]:
    with Database(settings) as database:
        database.create_schema()
        database.connection.executescript(SEED_SQL)
        create_user(database, "u_alice", "alice-pass", "student", "S001")
        create_user(database, "u_bob", "bob-pass", "student", "S003")
        create_user(database, "u_admin", "admin-pass", "admin", None)
    services = AskServices(
        search=cast(SearchServices, None),
        client=llm,
        courses=load_courses(FIXTURE_COURSES_PATH),
    )
    state = ApiState(
        settings=settings,
        jwt_secret=SECRET,
        ask_services=services,
        history=ChatHistory(settings),
    )
    with TestClient(create_app(state)) as test_client:
        yield test_client


def login(client: TestClient, user_id: str, password: str) -> dict[str, str]:
    response = client.post("/login", json={"user_id": user_id, "password": password})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def ask(client: TestClient, headers: dict[str, str], body: dict[str, Any]) -> Any:
    return client.post("/ask", json=body, headers=headers)


def test_login_wrong_password_is_401(client: TestClient) -> None:
    response = client.post("/login", json={"user_id": "u_alice", "password": "nope"})
    assert response.status_code == 401
    assert response.json() == {"detail": "Wrong user id or password"}


def test_password_with_spaces_is_not_trimmed(client: TestClient, settings: Settings) -> None:
    with Database(settings) as database:
        create_user(database, "u_space", " padded pass ", "admin", None)
    login(client, "u_space", " padded pass ")
    response = client.post("/login", json={"user_id": "u_space", "password": "padded pass"})
    assert response.status_code == 401


def test_student_gets_own_marks_only(client: TestClient, llm: FakeLlm) -> None:
    response = ask(
        client, login(client, "u_alice", "alice-pass"), {"question": "What are my marks in OS?"}
    )
    assert response.status_code == 200
    assert response.json()["answer"] == "Here are your marks."
    assert response.json()["intents"] == ["marks"]
    prompt = llm.answer_prompts[-1]
    assert all(score in prompt for score in STUDENT_A_SCORES)
    assert not any(score in prompt for score in STUDENT_B_SCORES)


@pytest.mark.parametrize("field", ["student_id", "user_id", "role"])
def test_extra_identity_fields_are_rejected(client: TestClient, llm: FakeLlm, field: str) -> None:
    body = {"question": "What are my marks in OS?", field: "S003"}
    response = ask(client, login(client, "u_alice", "alice-pass"), body)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request"}
    assert llm.answer_prompts == []


def test_missing_and_bad_tokens_are_401(client: TestClient, settings: Settings) -> None:
    body = {"question": "What are my marks in OS?"}
    assert ask(client, {}, body).status_code == 401
    assert ask(client, {"Authorization": "Bearer junk"}, body).status_code == 401
    bob = Caller(user_id="u_bob", role="student", student_id="S003")
    forged = create_access_token(bob, settings, "x" * 48)
    assert ask(client, {"Authorization": f"Bearer {forged}"}, body).status_code == 401


def test_tampered_student_id_in_token_is_401(client: TestClient) -> None:
    headers = login(client, "u_alice", "alice-pass")
    token = headers["Authorization"].removeprefix("Bearer ")
    claims = jwt.decode(token, options={"verify_signature": False})
    unsigned = jwt.encode({**claims, "student_id": "S003"}, None, algorithm="none")
    response = ask(client, {"Authorization": f"Bearer {unsigned}"}, {"question": "x"})
    assert response.status_code == 401


def test_expired_token_is_401(client: TestClient, settings: Settings) -> None:
    alice = Caller(user_id="u_alice", role="student", student_id="S001")
    issued = datetime.now(UTC) - timedelta(minutes=settings.auth.jwt_expiry_min + 1)
    token = create_access_token(alice, settings, SECRET, issued_at=issued)
    response = ask(client, {"Authorization": f"Bearer {token}"}, {"question": "x"})
    assert response.status_code == 401


def test_history_is_kept_per_user(client: TestClient, llm: FakeLlm) -> None:
    alice = login(client, "u_alice", "alice-pass")
    bob = login(client, "u_bob", "bob-pass")
    ask(client, alice, {"question": "What are my marks in OS?"})
    ask(client, bob, {"question": "What are my marks in OS?"})
    history = cast(ApiState, client.app.state.api).history
    assert len(history.recent("u_alice")) == len(history.recent("u_bob")) == 1
    prompt = llm.answer_prompts[-1]
    assert all(score in prompt for score in STUDENT_B_SCORES)
    assert not any(score in prompt for score in STUDENT_A_SCORES)
