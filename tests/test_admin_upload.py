from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from src.api.auth import create_user
from src.api.main import create_app
from src.api.routes import ApiState
from src.config import Settings, load_settings
from src.data.db import Database
from src.index.bm25 import BM25Index
from src.index.store import ChromaStore
from src.ingest.courses import load_courses
from src.ingest.pipeline import IngestTools
from src.ingest.register import find_document
from src.llm.ask import AskServices
from src.llm.client import OllamaClient
from src.llm.rewrite import ChatHistory
from src.retrieve.search import SearchServices
from tests.test_cli import (
    CALENDAR_LINES,
    RULES_LINES,
    HashingEmbedder,
    OverlapReranker,
    count_words,
    write_pdf,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = PROJECT_ROOT / "tests" / "fixtures" / "courses.json"
CALENDAR_NAME = "academic_calendar_winter.pdf"
STUDENT_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S1', 'Fake One', 1, 1, '2023');
"""
TWO_COURSES = [
    "Course Syllabus",
    "BCSE303L Operating Systems",
    "Module 1 Introduction",
    "BCSE302L Database Systems",
    "Module 1 Introduction",
]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(
        update={
            "sqlite": tmp_path / "test.db",
            "documents": tmp_path / "documents",
            "chroma": tmp_path / "chroma",
            "courses": FIXTURE_COURSES_PATH,
        }
    )
    return base.model_copy(update={"paths": paths})


@pytest.fixture
def state(settings: Settings) -> ApiState:
    with Database(settings) as database:
        database.create_schema()
        database.connection.executescript(STUDENT_SQL)
        create_user(database, "u_admin", "admin-pass", "admin", None)
        create_user(database, "u_student", "student-pass", "student", "S1")
    store = ChromaStore(settings, settings.models.embedding)
    embedder = HashingEmbedder(settings)
    courses = load_courses(FIXTURE_COURSES_PATH)
    search_services = SearchServices(
        store=store,
        bm25=BM25Index(store, settings),
        embedder=embedder,
        reranker=OverlapReranker(settings),
    )
    tools = IngestTools(
        settings=settings,
        store=store,
        embedder=embedder,
        count_tokens=count_words,
        courses=courses,
    )
    return ApiState(
        settings=settings,
        jwt_secret="x" * 32,
        ask_services=AskServices(
            search=search_services,
            client=cast(OllamaClient, None),
            courses=courses,
        ),
        history=ChatHistory(settings),
        ingest_tools=tools,
    )


@pytest.fixture
def client(state: ApiState) -> Iterator[TestClient]:
    with TestClient(create_app(state)) as test_client:
        yield test_client


def headers_of(client: TestClient, user_id: str, password: str) -> dict[str, str]:
    response = client.post("/login", json={"user_id": user_id, "password": password})
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def admin_headers(client: TestClient) -> dict[str, str]:
    return headers_of(client, "u_admin", "admin-pass")


def make_pdf_bytes(tmp_path: Path, lines: list[str]) -> bytes:
    path = tmp_path / "made.pdf"
    write_pdf(path, lines)
    return path.read_bytes()


def upload(
    client: TestClient,
    content: bytes,
    name: str = CALENDAR_NAME,
    headers: dict[str, str] | None = None,
) -> Response:
    return client.post(
        "/admin/upload",
        files={"file": (name, content, "application/pdf")},
        headers=headers or admin_headers(client),
    )


def test_upload_proposes_type_and_is_not_searchable_yet(
    client: TestClient, state: ApiState, tmp_path: Path
) -> None:
    response = upload(client, make_pdf_bytes(tmp_path, CALENDAR_LINES))
    assert response.status_code == 200
    body = response.json()
    assert body["doc_id"] == "academic_calendar_winter"
    assert body["doc_type"] == "calendar"
    assert state.ask_services.search.store.count() == 0
    assert state.ask_services.search.bm25.count() == 0


def test_confirm_makes_doc_searchable(client: TestClient, state: ApiState, tmp_path: Path) -> None:
    upload(client, make_pdf_bytes(tmp_path, CALENDAR_LINES))
    response = client.post(
        "/admin/docs/academic_calendar_winter/confirm",
        json={"doc_type": "circular"},
        headers=admin_headers(client),
    )
    assert response.status_code == 200
    assert response.json()["doc_type"] == "circular"
    assert response.json()["chunks"] > 0
    assert state.ask_services.search.bm25.count() > 0
    search = client.post(
        "/search",
        json={"query": "commencement of classes", "doc_type": "circular"},
        headers=admin_headers(client),
    )
    assert search.status_code == 200
    assert search.json()["results"]


def test_multi_course_doc_warns_on_upload(client: TestClient, tmp_path: Path) -> None:
    response = upload(client, make_pdf_bytes(tmp_path, TWO_COURSES), "two_courses_syllabus.pdf")
    assert response.status_code == 200
    assert any("multiple courses" in warning for warning in response.json()["warnings"])


def test_student_gets_403_on_both_routes(client: TestClient, tmp_path: Path) -> None:
    student = headers_of(client, "u_student", "student-pass")
    assert (
        upload(client, make_pdf_bytes(tmp_path, CALENDAR_LINES), headers=student).status_code == 403
    )
    confirm = client.post("/admin/docs/x/confirm", json={"doc_type": "rules"}, headers=student)
    assert confirm.status_code == 403


def test_no_token_is_401(client: TestClient) -> None:
    response = client.post("/admin/upload", files={"file": ("a.pdf", b"%PDF", "application/pdf")})
    assert response.status_code == 401


def test_non_pdf_is_rejected(client: TestClient, state: ApiState) -> None:
    assert upload(client, b"hello", "notes.txt").status_code == 422
    assert upload(client, b"not a pdf", "fake.pdf").status_code == 422
    assert not state.settings.paths.documents.exists()


def test_existing_name_is_409(client: TestClient, tmp_path: Path) -> None:
    content = make_pdf_bytes(tmp_path, CALENDAR_LINES)
    assert upload(client, content).status_code == 200
    confirm = "/admin/docs/academic_calendar_winter/confirm"
    client.post(confirm, json={"doc_type": "calendar"}, headers=admin_headers(client))
    assert upload(client, content).status_code == 409


def test_path_in_file_name_is_stripped(client: TestClient, state: ApiState, tmp_path: Path) -> None:
    response = upload(client, make_pdf_bytes(tmp_path, CALENDAR_LINES), "../../evil.pdf")
    assert response.status_code == 200
    assert response.json()["file_name"] == "evil.pdf"
    assert (state.settings.paths.documents / "evil.pdf").is_file()


def test_confirm_unknown_upload_is_404(client: TestClient) -> None:
    response = client.post(
        "/admin/docs/nothing/confirm", json={"doc_type": "rules"}, headers=admin_headers(client)
    )
    assert response.status_code == 404


@pytest.mark.parametrize("name", ["x.pdf:s.pdf", "bad name .pdf", "con..pdf", ".pdf"])
def test_unsafe_file_names_are_rejected(client: TestClient, tmp_path: Path, name: str) -> None:
    assert upload(client, make_pdf_bytes(tmp_path, CALENDAR_LINES), name).status_code == 422


def test_unconfirmed_upload_can_be_uploaded_again(client: TestClient, tmp_path: Path) -> None:
    assert upload(client, make_pdf_bytes(tmp_path, CALENDAR_LINES)).status_code == 200
    assert upload(client, make_pdf_bytes(tmp_path, RULES_LINES)).status_code == 200


def test_confirm_of_an_added_doc_is_409(client: TestClient, tmp_path: Path) -> None:
    upload(client, make_pdf_bytes(tmp_path, CALENDAR_LINES))
    url = "/admin/docs/academic_calendar_winter/confirm"
    body = {"doc_type": "calendar"}
    assert client.post(url, json=body, headers=admin_headers(client)).status_code == 200
    assert client.post(url, json=body, headers=admin_headers(client)).status_code == 409


def test_corrupt_pdf_is_422_and_leaves_no_file(client: TestClient, state: ApiState) -> None:
    response = upload(client, b"%PDF-1.4 broken", "broken.pdf")
    assert response.status_code == 422
    assert not (state.settings.paths.documents / "broken.pdf").exists()


def add_calendar(client: TestClient, tmp_path: Path) -> bytes:
    content = make_pdf_bytes(tmp_path, CALENDAR_LINES)
    upload(client, content)
    url = "/admin/docs/academic_calendar_winter/confirm"
    client.post(url, json={"doc_type": "calendar"}, headers=admin_headers(client))
    return content


def test_replace_swaps_chunks_and_bumps_ingested_at(
    client: TestClient, state: ApiState, tmp_path: Path
) -> None:
    add_calendar(client, tmp_path)
    store = state.ask_services.search.store
    with Database(state.settings) as database:
        before = find_document(database, "academic_calendar_winter")
    response = client.put(
        "/admin/docs/academic_calendar_winter",
        files={"file": (CALENDAR_NAME, make_pdf_bytes(tmp_path, RULES_LINES), "application/pdf")},
        headers=admin_headers(client),
    )
    assert response.status_code == 200
    assert response.json()["doc_type"] == "calendar"
    assert response.json()["unchanged"] is False
    with Database(state.settings) as database:
        after = find_document(database, "academic_calendar_winter")
    assert before is not None and after is not None
    assert after.ingested_at > before.ingested_at
    assert store.count() == response.json()["chunks"]
    assert state.ask_services.search.bm25.count() == store.count()


def test_replace_with_same_file_is_unchanged(client: TestClient, tmp_path: Path) -> None:
    content = add_calendar(client, tmp_path)
    response = client.put(
        "/admin/docs/academic_calendar_winter",
        files={"file": (CALENDAR_NAME, content, "application/pdf")},
        headers=admin_headers(client),
    )
    assert response.status_code == 200
    assert response.json()["unchanged"] is True


def test_replace_rejects_non_pdf_and_unknown_doc(client: TestClient, tmp_path: Path) -> None:
    add_calendar(client, tmp_path)
    bad = client.put(
        "/admin/docs/academic_calendar_winter",
        files={"file": ("x.pdf", b"nope", "application/pdf")},
        headers=admin_headers(client),
    )
    assert bad.status_code == 422
    missing = client.put(
        "/admin/docs/ghost",
        files={"file": ("x.pdf", make_pdf_bytes(tmp_path, RULES_LINES), "application/pdf")},
        headers=admin_headers(client),
    )
    assert missing.status_code == 404


def test_delete_removes_chunks_row_and_file(
    client: TestClient, state: ApiState, tmp_path: Path
) -> None:
    add_calendar(client, tmp_path)
    response = client.delete("/admin/docs/academic_calendar_winter", headers=admin_headers(client))
    assert response.status_code == 200
    assert response.json()["chunks_deleted"] > 0
    assert state.ask_services.search.store.count() == 0
    assert state.ask_services.search.bm25.count() == 0
    assert not (state.settings.paths.documents / CALENDAR_NAME).exists()
    with Database(state.settings) as database:
        assert find_document(database, "academic_calendar_winter") is None
    again = client.delete("/admin/docs/academic_calendar_winter", headers=admin_headers(client))
    assert again.status_code == 404


def test_student_gets_403_on_replace_and_delete(client: TestClient, tmp_path: Path) -> None:
    student = headers_of(client, "u_student", "student-pass")
    pdf = make_pdf_bytes(tmp_path, CALENDAR_LINES)
    replace = client.put(
        "/admin/docs/x", files={"file": ("x.pdf", pdf, "application/pdf")}, headers=student
    )
    assert replace.status_code == 403
    assert client.delete("/admin/docs/x", headers=student).status_code == 403


def test_status_reports_no_mismatch_by_default(client: TestClient) -> None:
    response = client.get("/admin/status", headers=admin_headers(client))
    assert response.status_code == 200
    assert response.json() == {"model_mismatch": None}


def test_status_reports_embedding_model_mismatch(client: TestClient, state: ApiState) -> None:
    assert state.ingest_tools is not None
    state.ingest_tools.store.model_mismatch_warning = "Reindex all documents."
    response = client.get("/admin/status", headers=admin_headers(client))
    assert response.json() == {"model_mismatch": "Reindex all documents."}


def test_student_gets_403_on_status(client: TestClient) -> None:
    student = headers_of(client, "u_student", "student-pass")
    assert client.get("/admin/status", headers=student).status_code == 403
