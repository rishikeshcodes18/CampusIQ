import sqlite3
from pathlib import Path

import pytest

from src import cli
from src.config import load_settings
from src.index.store import ChromaStore
from src.ingest import register
from tests.test_cli import (
    CALENDAR_LINES,
    RULES_LINES,
    HashingEmbedder,
    count_words,
    write_config,
    write_pdf,
)

RULES_FILE = "academic_regulations_2024.pdf"
RULES_DOC_ID = "academic_regulations_2024"


@pytest.fixture(autouse=True)
def fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "Embedder", HashingEmbedder)
    monkeypatch.setattr(cli, "load_token_counter", lambda settings: count_words)


@pytest.fixture
def documents(tmp_path: Path) -> Path:
    folder = tmp_path / "documents"
    folder.mkdir()
    write_pdf(folder / RULES_FILE, RULES_LINES)
    write_pdf(folder / "academic_calendar_winter.pdf", CALENDAR_LINES)
    return folder


def ingest(config_path: Path, path: Path, *flags: str) -> int:
    return cli.main(["--config", str(config_path), "ingest", str(path), *flags])


def document_rows(config_path: Path) -> dict[str, sqlite3.Row]:
    settings = load_settings(config_path)
    connection = sqlite3.connect(settings.paths.sqlite)
    connection.row_factory = sqlite3.Row
    rows = connection.execute("SELECT * FROM documents").fetchall()
    connection.close()
    return {row["doc_id"]: row for row in rows}


def chunk_stamps(config_path: Path) -> dict[str, set[str | None]]:
    settings = load_settings(config_path)
    store = ChromaStore(settings, settings.models.embedding)
    metadatas = store.collection.get(include=["metadatas"])["metadatas"] or []
    stamps: dict[str, set[str | None]] = {}
    for metadata in metadatas:
        stamps.setdefault(str(metadata["doc_id"]), set()).add(metadata.get("ingested_at"))
    return stamps


def test_every_chunk_and_document_row_has_ingested_at(tmp_path: Path, documents: Path) -> None:
    config_path = write_config(tmp_path)
    assert ingest(config_path, documents) == 0
    rows = document_rows(config_path)
    stamps = chunk_stamps(config_path)
    assert set(rows) == {RULES_DOC_ID, "academic_calendar_winter"}
    for doc_id, row in rows.items():
        assert row["ingested_at"]
        assert row["file_name"] == f"{doc_id}.pdf"
        assert len(row["file_hash"]) == 64
        assert stamps[doc_id] == {row["ingested_at"]}


def test_same_file_keeps_ingested_at(
    tmp_path: Path, documents: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_config(tmp_path)
    ingest(config_path, documents)
    first = document_rows(config_path)[RULES_DOC_ID]["ingested_at"]
    capsys.readouterr()
    assert ingest(config_path, documents) == 0
    assert "unchanged, skipped" in capsys.readouterr().out
    assert document_rows(config_path)[RULES_DOC_ID]["ingested_at"] == first
    assert chunk_stamps(config_path)[RULES_DOC_ID] == {first}


def test_changed_file_gets_newer_ingested_at(tmp_path: Path, documents: Path) -> None:
    config_path = write_config(tmp_path)
    ingest(config_path, documents)
    rows_before = document_rows(config_path)
    write_pdf(documents / RULES_FILE, [*RULES_LINES, "3.4 Re-exam. A re-exam is held in June."])
    assert ingest(config_path, documents) == 0
    rows_after = document_rows(config_path)
    old_stamp = rows_before[RULES_DOC_ID]["ingested_at"]
    new_stamp = rows_after[RULES_DOC_ID]["ingested_at"]
    assert new_stamp > old_stamp
    assert rows_after[RULES_DOC_ID]["file_hash"] != rows_before[RULES_DOC_ID]["file_hash"]
    assert chunk_stamps(config_path)[RULES_DOC_ID] == {new_stamp}
    calendar_id = "academic_calendar_winter"
    assert rows_after[calendar_id]["ingested_at"] == rows_before[calendar_id]["ingested_at"]


def test_reindex_reingests_same_file_with_kept_ingested_at(tmp_path: Path, documents: Path) -> None:
    config_path = write_config(tmp_path)
    ingest(config_path, documents)
    first = document_rows(config_path)[RULES_DOC_ID]["ingested_at"]
    assert ingest(config_path, documents, "--reindex") == 0
    assert chunk_stamps(config_path)[RULES_DOC_ID] == {first}


def test_doc_type_override_reingests_same_file(tmp_path: Path, documents: Path) -> None:
    config_path = write_config(tmp_path)
    ingest(config_path, documents)
    assert ingest(config_path, documents / RULES_FILE, "--doc-type", "circular") == 0
    assert document_rows(config_path)[RULES_DOC_ID]["doc_type"] == "circular"


def test_file_hash_and_timestamp_helpers(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"abc")
    assert register.file_sha256(sample) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert register.utc_now_iso().endswith("+00:00")
