import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from huggingface_hub import constants as hf_constants
from huggingface_hub import try_to_load_from_cache
from torch.nn import Sigmoid

from src.config import Settings, load_settings
from src.errors import LlmError, RetrievalError
from src.index.bm25 import BM25Index, tokenize
from src.index.embed import Embedder
from src.index.store import ChromaStore
from src.ingest.chunk import ChunkRecord
from src.retrieve import rerank
from src.retrieve.fuse import rrf_fuse
from src.retrieve.rerank import Reranker
from src.retrieve.search import SearchScope, SearchServices, scope_filter, search

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL = "test/model"

CONCEPT_GROUPS = [
    {"attendance", "present", "presence", "class", "classes"},
    {"deadlock", "deadlocks", "stuck", "waiting", "processes"},
    {"database", "dbms", "normal", "forms", "normalisation"},
    {"fee", "fees", "pay", "paid", "payment", "money"},
]
STOPWORDS = {
    "how",
    "often",
    "do",
    "students",
    "need",
    "in",
    "the",
    "is",
    "who",
    "a",
    "what",
    "when",
}


def concepts(text: str) -> set[str]:
    found = set()
    for token in tokenize(text):
        if token in STOPWORDS:
            continue
        group = next((index for index, words in enumerate(CONCEPT_GROUPS) if token in words), None)
        found.add(f"group{group}" if group is not None else token)
    return found


class ConceptEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            tokens = tokenize(text)
            vector = [sum(token in words for token in tokens) for words in CONCEPT_GROUPS]
            vector.append(0.1)
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append([value / norm for value in vector])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]


class ConceptReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        query_concepts = concepts(query)
        if not query_concepts:
            return [0.0 for _ in texts]
        return [len(query_concepts & concepts(text)) / len(query_concepts) for text in texts]


def make_chunk(
    chunk_id: str,
    text: str,
    course_code: str | None = None,
    is_latest: bool = True,
    page: int = 1,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        doc_type="syllabus" if course_code else "rules",
        course_code=course_code,
        module_no=3 if course_code else None,
        heading_path="Heading",
        page_start=page,
        page_end=page + 1,
        text=text,
        extract_conf=0.95,
        min_digit_conf=1.0,
        source="text",
        is_latest=is_latest,
    )


CHUNKS = [
    make_chunk("os1", "BCSE303L Operating Systems module 3 deadlock", "BCSE303L", page=4),
    make_chunk("db1", "BCSE302L Database Systems normal forms", "BCSE302L"),
    make_chunk("reg1", "Minimum attendance required is 75 percent", page=7),
    make_chunk("reg2", "Re-examination fee must be paid before the deadline"),
    make_chunk("old1", "Minimum attendance required is 80 percent", is_latest=False),
]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(update={"chroma": tmp_path / "chroma"})
    return base.model_copy(update={"paths": paths})


def build_services(settings: Settings, chunks: list[ChunkRecord]) -> SearchServices:
    embedder = ConceptEmbedder()
    store = ChromaStore(settings, MODEL)
    if chunks:
        store.upsert(chunks, embedder.embed([chunk.text for chunk in chunks]))
    return SearchServices(
        store=store, bm25=BM25Index(store, settings), embedder=embedder, reranker=ConceptReranker()
    )


def result_ids(
    query: str, settings: Settings, services: SearchServices, **scope: str | int
) -> list[str]:
    return [result.chunk_id for result in search(query, SearchScope(**scope), settings, services)]


def test_course_code_query_finds_its_chunk(settings: Settings) -> None:
    services = build_services(settings, CHUNKS)
    results = search("BCSE303L syllabus", SearchScope(), settings, services)
    top = results[0]
    assert top.chunk_id == "os1"
    assert top.bm25_rank == 1
    assert (top.doc_id, top.page_start, top.page_end) == ("doc_os1", 4, 5)
    assert top.extract_conf == 0.95
    assert top.heading_path == "Heading"
    assert top.file_name is None


def test_paraphrase_finds_its_chunk_by_vector_only(settings: Settings) -> None:
    services = build_services(settings, CHUNKS)
    query = "how often do students need presence in class"
    assert services.bm25.search(query, top_k=20) == []
    results = search(query, SearchScope(), settings, services)
    assert results[0].chunk_id == "reg1"
    assert results[0].bm25_rank is None
    assert results[0].vector_rank == 1


def test_unrelated_query_gives_no_info(settings: Settings) -> None:
    services = build_services(settings, CHUNKS)
    assert result_ids("who won the cricket match yesterday", settings, services) == []


def test_old_versions_are_never_returned(settings: Settings) -> None:
    services = build_services(settings, CHUNKS)
    assert "old1" not in result_ids("minimum attendance percent", settings, services)


def test_scope_filters_both_searches(settings: Settings) -> None:
    services = build_services(settings, CHUNKS)
    ids = result_ids("systems", settings, services, course_code="BCSE302L")
    assert ids == ["db1"]
    rules_ids = result_ids("deadlock fee", settings, services, doc_type="rules")
    assert rules_ids[0] == "reg2"
    assert "os1" not in rules_ids


def test_scope_filter_always_has_is_latest() -> None:
    assert scope_filter(SearchScope()) == {"is_latest": True}
    assert scope_filter(SearchScope(doc_type="syllabus", module_no=3)) == {
        "is_latest": True,
        "doc_type": "syllabus",
        "module_no": 3,
    }


def test_rerank_keep_limits_results(settings: Settings) -> None:
    services = build_services(settings, CHUNKS)
    retrieve = settings.retrieve.model_copy(update={"rerank_keep": 1})
    narrow = settings.model_copy(update={"retrieve": retrieve})
    assert len(search("systems deadlock attendance fee", SearchScope(), narrow, services)) == 1


def test_results_sorted_by_rerank_score(settings: Settings) -> None:
    services = build_services(settings, CHUNKS)
    results = search("deadlock fee", SearchScope(), settings, services)
    scores = [result.rerank_score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_empty_store_and_blank_query_give_nothing(settings: Settings) -> None:
    services = build_services(settings, [])
    assert result_ids("attendance", settings, services) == []
    assert result_ids("   ", settings, build_services(settings, CHUNKS)) == []


def test_model_mismatch_blocks_search(settings: Settings) -> None:
    build_services(settings, CHUNKS)
    store = ChromaStore(settings, "test/other-model")
    services = SearchServices(
        store=store,
        bm25=BM25Index(store, settings),
        embedder=ConceptEmbedder(),
        reranker=ConceptReranker(),
    )
    with pytest.raises(RetrievalError, match="Reindex"):
        search("attendance", SearchScope(), settings, services)


def test_rrf_scores_and_ranks() -> None:
    fused = rrf_fuse(["a", "b"], ["b", "c"], rrf_k=60)
    by_id = {candidate.chunk_id: candidate for candidate in fused}
    assert by_id["b"].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["a"].rrf_score == pytest.approx(1 / 61)
    assert by_id["c"].rrf_score == pytest.approx(1 / 62)
    assert (by_id["b"].bm25_rank, by_id["b"].vector_rank) == (2, 1)
    assert (by_id["c"].bm25_rank, by_id["c"].vector_rank) == (None, 2)
    assert [candidate.chunk_id for candidate in fused] == ["b", "a", "c"]


def test_rrf_empty_lists() -> None:
    assert rrf_fuse([], [], rrf_k=60) == []


def test_reranker_loads_model_once_and_scores_pairs(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = MagicMock()
    model.predict.side_effect = lambda pairs, **kwargs: np.arange(len(pairs), dtype=float)
    model_class = MagicMock(return_value=model)
    monkeypatch.setattr(rerank, "CrossEncoder", model_class)
    reranker = Reranker(settings)
    assert reranker.score("q", ["x", "y"]) == [0.0, 1.0]
    assert reranker.score("q", []) == []
    model_class.assert_called_once()
    assert model_class.call_args.args == (settings.models.reranker,)
    assert isinstance(model_class.call_args.kwargs["activation_fn"], Sigmoid)
    assert model.predict.call_args.args[0] == [("q", "x"), ("q", "y")]


def model_is_cached(model_name: str) -> bool:
    return isinstance(try_to_load_from_cache(model_name, "config.json"), str)


def ollama_has_model(settings: Settings) -> bool:
    try:
        Embedder(settings)
    except LlmError:
        return False
    return True


CONFIG_SETTINGS = load_settings(PROJECT_ROOT / "config.yaml")
REAL_MODELS_READY = model_is_cached(CONFIG_SETTINGS.models.reranker) and ollama_has_model(
    CONFIG_SETTINGS
)


@pytest.mark.skipif(
    not REAL_MODELS_READY, reason="reranker not in HF cache or embedding not in Ollama"
)
def test_real_models_paraphrase_and_unrelated(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    embedder = Embedder(settings)
    store = ChromaStore(settings, embedder.model_name)
    store.upsert(CHUNKS, embedder.embed([chunk.text for chunk in CHUNKS]))
    services = SearchServices(
        store=store, bm25=BM25Index(store, settings), embedder=embedder, reranker=Reranker(settings)
    )
    paraphrase = "what percentage of classes must a student be present for"
    assert result_ids(paraphrase, settings, services)[0] == "reg1"
    assert result_ids("who won the cricket match yesterday", settings, services) == []
