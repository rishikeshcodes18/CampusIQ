from collections.abc import Iterator
from pathlib import Path

import pytest

from src.config import Settings, load_settings
from src.data.db import Database
from src.index.bm25 import BM25Index
from src.index.delete_doc import delete_document
from src.index.store import ChromaStore
from src.ingest.chunk import ChunkRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL = "test/model"
DOC_IDS = ["regs_2023", "circular_2025"]
INSERT_DOCUMENT = (
    "INSERT INTO documents (doc_id, file_name, file_hash, doc_type, ingested_at) "
    "VALUES (?, ?, ?, 'rules', '2026-12-08')"
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(
        update={"sqlite": tmp_path / "test.db", "chroma": tmp_path / "chroma"}
    )
    return base.model_copy(update={"paths": paths})


def add_documents(database: Database) -> None:
    for doc_id in DOC_IDS:
        database.connection.execute(INSERT_DOCUMENT, (doc_id, f"{doc_id}.pdf", doc_id))


@pytest.fixture
def database(settings: Settings) -> Iterator[Database]:
    with Database(settings) as opened:
        opened.create_schema()
        add_documents(opened)
        yield opened


def make_chunk(chunk_id: str, doc_id: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_type="rules",
        course_code=None,
        module_no=None,
        heading_path="Heading",
        page_start=1,
        page_end=1,
        text=text,
        extract_conf=1.0,
        min_digit_conf=1.0,
        source="text",
    )


@pytest.fixture
def store(settings: Settings) -> ChromaStore:
    opened = ChromaStore(settings, MODEL)
    chunks = [
        make_chunk("r1", "regs_2023", "Minimum pass mark is 50 in total"),
        make_chunk("r2", "regs_2023", "FAT weightage is 40 percent"),
        make_chunk("c1", "circular_2025", "Revised pass mark is 45 in total"),
        make_chunk("c2", "circular_2025", "Revised FAT minimum is 35 percent"),
    ]
    opened.upsert(chunks, [[float(index + 1), 1.0] for index in range(len(chunks))])
    return opened


def chunk_ids_of(store: ChromaStore, doc_id: str) -> list[str]:
    return store.collection.get(where={"doc_id": doc_id}, include=[])["ids"]


def document_count(database: Database, doc_id: str) -> int:
    query = "SELECT COUNT(*) FROM documents WHERE doc_id = ?"
    return database.connection.execute(query, (doc_id,)).fetchone()[0]


def test_delete_removes_chunks_bm25_entries_and_document_row(
    database: Database, store: ChromaStore, settings: Settings
) -> None:
    bm25 = BM25Index(store, settings)
    result = delete_document("circular_2025", database, store, bm25)
    assert (result.chunks_deleted, result.document_deleted) == (2, True)
    assert chunk_ids_of(store, "circular_2025") == []
    assert document_count(database, "circular_2025") == 0
    assert bm25.count() == store.count() == 2
    assert all(metadata["doc_id"] != "circular_2025" for metadata in bm25.snapshot.metadatas)
    assert {hit.chunk_id for hit in bm25.search("revised pass mark", top_k=5)} <= {"r1", "r2"}
    assert sorted(chunk_ids_of(store, "regs_2023")) == ["r1", "r2"]
    assert document_count(database, "regs_2023") == 1


def test_unknown_doc_deletes_nothing(
    database: Database, store: ChromaStore, settings: Settings
) -> None:
    bm25 = BM25Index(store, settings)
    result = delete_document("missing_doc", database, store, bm25)
    assert (result.chunks_deleted, result.document_deleted) == (0, False)
    assert store.count() == bm25.count() == 4


def test_chroma_failure_rolls_back_document_delete(
    settings: Settings, store: ChromaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Database(settings) as opened:
        opened.create_schema()
        add_documents(opened)

    def fail_delete(doc_id: str) -> int:
        raise RuntimeError(f"chroma down for {doc_id}")

    monkeypatch.setattr(store, "delete_doc", fail_delete)
    with pytest.raises(RuntimeError), Database(settings) as opened:
        delete_document("circular_2025", opened, store, BM25Index(store, settings))
    with Database(settings) as reopened:
        assert document_count(reopened, "circular_2025") == 1
