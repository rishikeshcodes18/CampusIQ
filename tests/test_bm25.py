from pathlib import Path

import pytest

from src.config import Settings, load_settings
from src.index.bm25 import BM25Index, tokenize
from src.index.store import ChromaStore, MetadataFilter, chroma_where
from src.ingest.chunk import ChunkRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL = "test/model"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(update={"chroma": tmp_path / "chroma"})
    return base.model_copy(update={"paths": paths})


def make_chunk(
    chunk_id: str, text: str, course_code: str | None = None, doc_id: str = "doc1"
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_type="syllabus" if course_code else "rules",
        course_code=course_code,
        module_no=None,
        heading_path="Heading",
        page_start=1,
        page_end=1,
        text=text,
        extract_conf=1.0,
        min_digit_conf=1.0,
        source="text",
    )


CHUNKS = [
    make_chunk("os1", "BCSE303L Operating Systems module 3 deadlock", "BCSE303L"),
    make_chunk("db1", "BCSE302L Database Systems normal forms", "BCSE302L"),
    make_chunk("reg1", "Minimum attendance required is 75 percent"),
    make_chunk("reg2", "Re-examination fee must be paid before the deadline"),
]


def fill_store(settings: Settings, chunks: list[ChunkRecord]) -> ChromaStore:
    store = ChromaStore(settings, MODEL)
    vectors = [[float(index + 1), 1.0] for index in range(len(chunks))]
    store.upsert(chunks, vectors)
    return store


def test_count_equals_chroma_count(settings: Settings) -> None:
    store = fill_store(settings, CHUNKS)
    assert BM25Index(store, settings).count() == store.count() == 4


def test_empty_store_gives_empty_index(settings: Settings) -> None:
    index = BM25Index(ChromaStore(settings, MODEL), settings)
    assert index.count() == 0
    assert index.search("deadlock", top_k=5) == []


def test_rebuild_follows_chroma_after_delete(settings: Settings) -> None:
    store = fill_store(settings, CHUNKS)
    other = make_chunk("x1", "Hostel rules for deadlock", doc_id="doc2")
    store.upsert([other], [[9.0, 1.0]])
    index = BM25Index(store, settings)
    assert index.count() == 5
    store.delete_doc("doc2")
    index.rebuild()
    assert index.count() == store.count() == 4
    assert "x1" not in [hit.chunk_id for hit in index.search("deadlock", top_k=5)]


def test_new_index_from_reopened_store_matches(settings: Settings) -> None:
    fill_store(settings, CHUNKS)
    reopened = ChromaStore(settings, MODEL)
    assert BM25Index(reopened, settings).count() == reopened.count()


def test_course_code_query_finds_its_chunk(settings: Settings) -> None:
    index = BM25Index(fill_store(settings, CHUNKS), settings)
    hits = index.search("bcse303l syllabus", top_k=5)
    assert hits[0].chunk_id == "os1"
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))


def test_no_shared_terms_gives_no_hits(settings: Settings) -> None:
    index = BM25Index(fill_store(settings, CHUNKS), settings)
    assert index.search("cricket score", top_k=5) == []


def test_filter_keeps_only_matching_metadata(settings: Settings) -> None:
    index = BM25Index(fill_store(settings, CHUNKS), settings)
    hits = index.search("systems", top_k=5, where={"course_code": "BCSE302L"})
    assert [hit.chunk_id for hit in hits] == ["db1"]


def test_filter_on_missing_key_does_not_match(settings: Settings) -> None:
    index = BM25Index(fill_store(settings, CHUNKS), settings)
    hits = index.search("attendance", top_k=5, where={"course_code": "BCSE303L"})
    assert hits == []


@pytest.mark.parametrize(
    "where",
    [
        {"is_latest": True},
        {"course_code": "BCSE302L"},
        {"is_latest": True, "doc_type": "syllabus"},
        {"is_latest": True, "course_code": "BCSE303L", "doc_type": "syllabus"},
        {"is_latest": False},
        {"is_latest": True, "doc_type": ["syllabus", "rules"]},
        {"doc_type": ["pyq"]},
    ],
)
def test_bm25_and_chroma_filters_select_same_chunks(
    settings: Settings, where: MetadataFilter
) -> None:
    store = fill_store(settings, CHUNKS)
    index = BM25Index(store, settings)
    all_terms = " ".join(chunk.text for chunk in CHUNKS)
    bm25_ids = {hit.chunk_id for hit in index.search(all_terms, top_k=10, where=where)}
    chroma_ids = set(store.collection.get(where=chroma_where(where), include=[])["ids"])
    assert bm25_ids == chroma_ids


def test_chroma_where_shapes() -> None:
    assert chroma_where({}) is None
    assert chroma_where({"is_latest": True}) == {"is_latest": {"$eq": True}}
    assert chroma_where({"is_latest": True, "module_no": 3}) == {
        "$and": [{"is_latest": {"$eq": True}}, {"module_no": {"$eq": 3}}]
    }
    assert chroma_where({"doc_type": ["rules", "circular"]}) == {
        "doc_type": {"$in": ["rules", "circular"]}
    }


def test_top_k_limits_hits(settings: Settings) -> None:
    index = BM25Index(fill_store(settings, CHUNKS), settings)
    assert len(index.search("systems", top_k=1)) == 1


def test_bm25_parameters_come_from_config(settings: Settings) -> None:
    retrieve = settings.retrieve.model_copy(
        update={"bm25_k1": 1.2, "bm25_b": 0.5, "bm25_epsilon": 0.1}
    )
    tuned = settings.model_copy(update={"retrieve": retrieve})
    index = BM25Index(fill_store(tuned, CHUNKS), tuned).snapshot.index
    assert index is not None
    assert (index.k1, index.b, index.epsilon) == (1.2, 0.5, 0.1)


def test_single_chunk_corpus_still_matches(settings: Settings) -> None:
    index = BM25Index(fill_store(settings, CHUNKS[:1]), settings)
    assert [hit.chunk_id for hit in index.search("deadlock", top_k=5)] == ["os1"]


def test_tokenize_lowercases_and_keeps_codes() -> None:
    assert tokenize("BCSE303L: Operating-Systems") == ["bcse303l", "operating", "systems"]
