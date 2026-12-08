import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.config import Settings, load_settings
from src.errors import IndexStoreError
from src.index.store import ChromaStore, chunk_metadata
from src.ingest.chunk import ChunkRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_A = "test/model-a"
MODEL_B = "test/model-b"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(update={"chroma": tmp_path / "chroma"})
    return base.model_copy(update={"paths": paths})


def make_chunk(index: int, course_code: str | None = None) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"chunk{index:04d}",
        doc_id="doc1",
        doc_type="rules",
        course_code=course_code,
        module_no=None,
        heading_path=f"Rules > {index}",
        page_start=1,
        page_end=2,
        text=f"Rules > {index}\n\nBody {index}",
        extract_conf=0.9,
        min_digit_conf=0.8,
        source="ocr",
    )


def fake_vectors(count: int) -> list[list[float]]:
    return [[float(index + 1), 1.0, 0.5] for index in range(count)]


def test_reingest_keeps_same_count(settings: Settings) -> None:
    chunks = [make_chunk(index) for index in range(5)]
    store = ChromaStore(settings, MODEL_A)
    store.upsert(chunks, fake_vectors(5))
    assert store.count() == 5
    store.upsert(chunks, fake_vectors(5))
    assert store.count() == 5
    reopened = ChromaStore(settings, MODEL_A)
    reopened.upsert(chunks, fake_vectors(5))
    assert reopened.count() == 5


def test_stores_text_and_metadata(settings: Settings) -> None:
    store = ChromaStore(settings, MODEL_A)
    store.upsert([make_chunk(1, "BCSE303L")], fake_vectors(1))
    stored = store.collection.get(ids=["chunk0001"], include=["documents", "metadatas"])
    assert stored["documents"] == ["Rules > 1\n\nBody 1"]
    metadata = stored["metadatas"][0]
    assert metadata["course_code"] == "BCSE303L"
    assert metadata["page_start"] == 1
    assert metadata["page_end"] == 2
    assert metadata["source"] == "ocr"
    assert metadata["is_latest"] is True
    assert "module_no" not in metadata


def test_chunk_metadata_drops_none_and_text() -> None:
    metadata = chunk_metadata(make_chunk(1))
    assert "text" not in metadata
    assert "chunk_id" not in metadata
    assert "course_code" not in metadata
    assert metadata["applies_to_batch"] == "all"


def test_same_model_has_no_warning(settings: Settings) -> None:
    ChromaStore(settings, MODEL_A)
    assert ChromaStore(settings, MODEL_A).model_mismatch_warning is None


def test_changed_model_warns_and_blocks_upsert(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    ChromaStore(settings, MODEL_A).upsert([make_chunk(1)], fake_vectors(1))
    with caplog.at_level(logging.WARNING):
        store = ChromaStore(settings, MODEL_B)
    assert store.model_mismatch_warning is not None
    assert MODEL_A in store.model_mismatch_warning
    assert any("Reindex" in record.message for record in caplog.records)
    with pytest.raises(IndexStoreError, match="Reindex"):
        store.upsert([make_chunk(2)], fake_vectors(1))
    assert store.count() == 1


def test_length_mismatch_raises(settings: Settings) -> None:
    store = ChromaStore(settings, MODEL_A)
    with pytest.raises(IndexStoreError, match="2 chunks but 1 embeddings"):
        store.upsert([make_chunk(1), make_chunk(2)], fake_vectors(1))


def test_replace_doc_removes_stale_chunks(settings: Settings) -> None:
    store = ChromaStore(settings, MODEL_A)
    store.replace_doc("doc1", [make_chunk(index) for index in range(5)], fake_vectors(5))
    other = make_chunk(9).model_copy(update={"doc_id": "doc2", "chunk_id": "other0001"})
    store.upsert([other], fake_vectors(1))
    store.replace_doc("doc1", [make_chunk(index) for index in range(3)], fake_vectors(3))
    assert store.count() == 4
    remaining = store.collection.get(where={"doc_id": "doc1"})["ids"]
    assert sorted(remaining) == ["chunk0000", "chunk0001", "chunk0002"]


def test_replace_doc_rejects_chunks_of_other_docs(settings: Settings) -> None:
    store = ChromaStore(settings, MODEL_A)
    store.upsert([make_chunk(1)], fake_vectors(1))
    with pytest.raises(IndexStoreError, match="other docs"):
        store.replace_doc("doc2", [make_chunk(2)], fake_vectors(1))
    assert store.count() == 1


def test_replace_doc_with_mismatched_model_keeps_old_chunks(settings: Settings) -> None:
    ChromaStore(settings, MODEL_A).upsert([make_chunk(1)], fake_vectors(1))
    store = ChromaStore(settings, MODEL_B)
    with pytest.raises(IndexStoreError, match="Reindex"):
        store.replace_doc("doc1", [make_chunk(2)], fake_vectors(1))
    assert store.count() == 1


def test_reset_clears_mismatch_and_allows_reindex(settings: Settings) -> None:
    ChromaStore(settings, MODEL_A).upsert([make_chunk(1)], fake_vectors(1))
    store = ChromaStore(settings, MODEL_B)
    store.reset()
    assert store.model_mismatch_warning is None
    assert store.count() == 0
    store.upsert([make_chunk(2)], fake_vectors(1))
    assert ChromaStore(settings, MODEL_B).model_mismatch_warning is None


def test_replace_doc_failed_upsert_keeps_old_chunks(settings: Settings) -> None:
    store = ChromaStore(settings, MODEL_A)
    store.upsert([make_chunk(index) for index in range(3)], fake_vectors(3))
    store.collection.upsert = MagicMock(side_effect=RuntimeError("disk full"))
    with pytest.raises(RuntimeError):
        store.replace_doc("doc1", [make_chunk(7)], fake_vectors(1))
    assert store.count() == 3


def test_upsert_splits_into_max_batch_size(settings: Settings) -> None:
    store = ChromaStore(settings, MODEL_A)
    store.max_batch_size = 2
    spy = MagicMock(wraps=store.collection.upsert)
    store.collection.upsert = spy
    store.upsert([make_chunk(index) for index in range(5)], fake_vectors(5))
    assert spy.call_count == 3
    assert store.count() == 5
