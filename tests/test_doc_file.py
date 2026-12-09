from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient

from src.api.auth import create_user
from src.api.main import create_app
from src.api.routes import DOCUMENT_NOT_FOUND, ApiState
from src.config import Settings, load_settings
from src.data.db import Database
from src.ingest.courses import load_courses
from src.llm.ask import AskServices
from src.llm.client import OllamaClient
from src.llm.rewrite import ChatHistory
from src.retrieve.search import SearchServices

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = PROJECT_ROOT / "tests" / "fixtures" / "courses.json"
PDF_BYTES = b"%PDF-1.4 fixture"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(
        update={"sqlite": tmp_path / "test.db", "documents": tmp_path / "documents"}
    )
    return base.model_copy(update={"paths": paths})


def add_document(database: Database, doc_id: str, file_name: str) -> None:
    database.connection.execute(
        "INSERT INTO documents (doc_id, file_name, file_hash, doc_type, ingested_at) "
        "VALUES (?, ?, 'hash', 'rules', '2026-01-01T00:00:00+00:00')",
        (doc_id, file_name),
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    nested = settings.paths.documents / "circulars"
    nested.mkdir(parents=True)
    (settings.paths.documents / "regulations.pdf").write_bytes(PDF_BYTES)
    (nested / "circular.pdf").write_bytes(PDF_BYTES)
    (nested / "Regs [R2021].pdf").write_bytes(PDF_BYTES)
    with Database(settings) as database:
        database.create_schema()
        add_document(database, "regulations", "regulations.pdf")
        add_document(database, "circular", "circular.pdf")
        add_document(database, "bracketed", "Regs [R2021].pdf")
        add_document(database, "gone", "gone.pdf")
        add_document(database, "escape", "..\\secret.pdf")
        create_user(database, "u_alice", "alice-pass", "admin", None)
    services = AskServices(
        search=cast(SearchServices, None),
        client=cast(OllamaClient, None),
        courses=load_courses(FIXTURE_COURSES_PATH),
    )
    state = ApiState(
        settings=settings,
        jwt_secret="x" * 32,
        ask_services=services,
        history=ChatHistory(settings),
    )
    with TestClient(create_app(state)) as test_client:
        yield test_client


def auth_headers(client: TestClient) -> dict[str, str]:
    response = client.post("/login", json={"user_id": "u_alice", "password": "alice-pass"})
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_logged_in_user_gets_the_pdf(client: TestClient) -> None:
    response = client.get("/docs/regulations", headers=auth_headers(client))
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content == PDF_BYTES


def test_pdf_in_a_subfolder_is_found(client: TestClient) -> None:
    response = client.get("/docs/circular", headers=auth_headers(client))
    assert response.status_code == 200


def test_file_name_with_brackets_is_found(client: TestClient) -> None:
    response = client.get("/docs/bracketed", headers=auth_headers(client))
    assert response.status_code == 200


def test_no_token_is_401(client: TestClient) -> None:
    assert client.get("/docs/regulations").status_code == 401


@pytest.mark.parametrize("doc_id", ["unknown", "gone", "escape"])
def test_missing_or_unsafe_doc_is_404(client: TestClient, doc_id: str) -> None:
    response = client.get(f"/docs/{doc_id}", headers=auth_headers(client))
    assert response.status_code == 404
    assert response.json() == {"detail": DOCUMENT_NOT_FOUND}
