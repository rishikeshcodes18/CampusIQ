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
from src.api.messages import LLM_UNAVAILABLE
from src.api.routes import ApiState
from src.config import Settings, load_settings
from src.data.db import Database
from src.data.tools import Caller
from src.errors import LlmError
from src.ingest.courses import load_courses
from src.llm import ask as ask_module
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
    "What is my CAT1 in OS?": {
        "intents": ["marks"],
        "course": "OS",
        "module_no": None,
        "exam": "CAT1",
    },
    "What is the pass mark?": {"intents": ["rules"], "course": None, "module_no": None},
    "What is deadlock in OS?": {
        "intents": ["syllabus"],
        "course": "OS",
        "module_no": None,
        "topic": "deadlock",
    },
    "What are my marks in BACSE303L?": {
        "intents": ["marks"],
        "course": "BACSE303L",
        "module_no": None,
    },
}
STUDENT_A_SCORES = (": 41 /", ": 37 /")
STUDENT_B_SCORES = (": 3 /", ": 0 /")


class FakeLlm:
    def __init__(self) -> None:
        self.answer_prompts: list[str] = []
        self.answer_replies: list[dict[str, Any]] = []
        self.rewrite_to: str | None = None

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if system == ROUTER_SYSTEM:
            return json.dumps(ROUTES[user])
        if messages[0].role == "system" and "rewrite" in system:
            latest = user.rsplit("Latest message: ", 1)[-1]
            return json.dumps({"stands_alone": False, "question": self.rewrite_to or latest})
        self.answer_prompts.append(user)
        if self.answer_replies:
            return json.dumps(self.answer_replies.pop(0))
        return json.dumps({"answer": "Here are your marks.", "cited_chunk_ids": []})

    def chat_stream(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> Iterator[str]:
        reply = self.chat(messages, response_format)
        yield from (reply[start : start + 4] for start in range(0, len(reply), 4))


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
    answer = response.json()["answer"]
    assert response.json()["intents"] == ["marks"]
    assert all(score in answer for score in STUDENT_A_SCORES)
    assert not any(score in answer for score in STUDENT_B_SCORES)
    assert llm.answer_prompts == []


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
    bob_answer = ask(client, bob, {"question": "What are my marks in OS?"}).json()["answer"]
    history = cast(ApiState, client.app.state.api).history
    assert len(history.recent("u_alice")) == len(history.recent("u_bob")) == 1
    assert all(score in bob_answer for score in STUDENT_B_SCORES)
    assert not any(score in bob_answer for score in STUDENT_A_SCORES)


def test_history_keeps_typed_question_not_rewrite(client: TestClient, llm: FakeLlm) -> None:
    alice = login(client, "u_alice", "alice-pass")
    ask(client, alice, {"question": "What are my marks in OS?"})
    llm.rewrite_to = "What are my marks in OS?"
    response = ask(client, alice, {"question": "and in that course?"})
    assert response.json()["intents"] == ["marks"]
    history = cast(ApiState, client.app.state.api).history
    assert history.recent("u_alice")[-1].question == "and in that course?"


def test_yes_to_did_you_mean_answers_the_first_question(client: TestClient, llm: FakeLlm) -> None:
    alice = login(client, "u_alice", "alice-pass")
    asked = ask(client, alice, {"question": "What are my marks in BACSE303L?"})
    assert asked.json()["answer"] == "Did you mean Operating Systems (BCSE303L)?"
    answered = ask(client, alice, {"question": "yes"})
    assert answered.json()["intents"] == ["marks"]
    assert all(score in answered.json()["answer"] for score in STUDENT_A_SCORES)


def ask_stream_events(
    client: TestClient, headers: dict[str, str], question: str
) -> list[dict[str, Any]]:
    response = client.post("/ask/stream", json={"question": question}, headers=headers)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in response.text.splitlines()]


def test_stream_sends_answer_text_before_done(client: TestClient, llm: FakeLlm) -> None:
    alice = login(client, "u_alice", "alice-pass")
    events = ask_stream_events(client, alice, "What is my CAT1 in OS?")
    types = [event["type"] for event in events]
    assert types.count("delta") > 1
    assert types[-1] == "done"
    assert set(types[:-1]) == {"delta"}
    streamed = "".join(event["text"] for event in events if event["type"] == "delta")
    assert streamed == "Here are your marks."
    done = events[-1]["answer"]
    assert done["answer"] == "Here are your marks."
    assert done["intents"] == ["marks"]
    assert '"score": 41.0' in llm.answer_prompts[-1]
    history = cast(ApiState, client.app.state.api).history
    assert len(history.recent("u_alice")) == 1


def test_stream_llm_failure_gives_error_event(
    client: TestClient, llm: FakeLlm, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_chat(*args: Any, **kwargs: Any) -> str:
        raise LlmError("Ollama at C:/secret/path failed")

    monkeypatch.setattr(llm, "chat", failing_chat)
    events = ask_stream_events(
        client, login(client, "u_alice", "alice-pass"), "What are my marks in OS?"
    )
    assert events == [{"type": "error", "message": LLM_UNAVAILABLE}]


def test_stream_without_token_is_401(client: TestClient) -> None:
    response = client.post("/ask/stream", json={"question": "What are my marks in OS?"})
    assert response.status_code == 401


def test_stream_rejected_reply_resets_then_streams_checked_answer(
    client: TestClient, llm: FakeLlm, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ask_module, "search", lambda *args: [search_hit()])
    llm.answer_replies = [
        {"answer": "Unchecked draft.", "cited_chunk_ids": ["not-supplied"]},
        {"answer": "You pass with 50 total.", "cited_chunk_ids": ["reg-pass"]},
    ]
    events = ask_stream_events(
        client, login(client, "u_alice", "alice-pass"), "What is the pass mark?"
    )
    types = [event["type"] for event in events]
    reset_at = types.index("reset")
    assert set(types[:reset_at]) == set(types[reset_at + 1 : -1]) == {"delta"}
    assert types[-1] == "done"
    texts = [event.get("text", "") for event in events]
    assert "".join(texts[:reset_at]) == "Unchecked draft."
    assert "".join(texts[reset_at + 1 : -1]) == "You pass with 50 total."
    done = events[-1]["answer"]
    assert done["answer"] == "You pass with 50 total."
    assert done["citations"] == [
        {
            "doc_id": "reg",
            "file_name": "regulations.pdf",
            "page": 5,
            "chunk_id": "reg-pass",
            "scanned": False,
        }
    ]


def test_stream_concept_question_sends_only_the_location(
    client: TestClient, llm: FakeLlm, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ask_module, "search", lambda *args: [search_hit()])
    explanation = "Deadlock is when processes wait on each other forever."
    llm.answer_replies = [
        {"answer": explanation, "cited_chunk_ids": ["reg-pass"], "concept_question": True}
    ]
    events = ask_stream_events(
        client, login(client, "u_alice", "alice-pass"), "What is deadlock in OS?"
    )
    assert [event["type"] for event in events] == ["done"]
    assert explanation not in json.dumps(events)
    assert "regulations.pdf, page 5" in events[0]["answer"]["answer"]


def test_stream_invalid_body_is_422_before_streaming(client: TestClient) -> None:
    headers = login(client, "u_alice", "alice-pass")
    for body in ({"question": ""}, {"question": "x", "student_id": "S003"}):
        response = client.post("/ask/stream", json=body, headers=headers)
        assert response.status_code == 422
        assert response.json() == {"detail": "Invalid request"}
