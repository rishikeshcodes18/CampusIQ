import logging
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.errors import RetrievalError
from src.index.bm25 import BM25Index
from src.index.store import ChromaStore, MetadataFilter, MetadataValue, chroma_where
from src.ingest.classify import DocType
from src.retrieve.fuse import FusedCandidate, rrf_fuse

logger = logging.getLogger(__name__)


class QueryEmbedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class PairScorer(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class SearchServices:
    store: ChromaStore
    bm25: BM25Index
    embedder: QueryEmbedder
    reranker: PairScorer


class SearchScope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_type: DocType | list[DocType] | None = None
    course_code: str | None = None
    module_no: int | None = None


class SearchResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    text: str
    doc_id: str
    file_name: str | None
    page_start: int
    page_end: int
    heading_path: str
    extract_conf: float
    doc_type: DocType | None = None
    course_code: str | None = None
    module_no: int | None = None
    ingested_at: str | None = None
    bm25_rank: int | None
    vector_rank: int | None
    rrf_score: float
    rerank_score: float


def scope_filter(scope: SearchScope) -> MetadataFilter:
    where: MetadataFilter = {"is_latest": True}
    where.update(scope.model_dump(exclude_none=True))
    return where


def vector_search(
    services: SearchServices, query: str, top_k: int, where: MetadataFilter
) -> list[str]:
    if services.store.count() == 0:
        return []
    query_vector = services.embedder.embed([query])[0]
    found = services.store.collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=chroma_where(where),
        include=[],
    )
    return list(found["ids"][0])


def fetch_chunks(
    store: ChromaStore, chunk_ids: list[str]
) -> dict[str, tuple[str, dict[str, MetadataValue]]]:
    records = store.collection.get(ids=chunk_ids, include=["documents", "metadatas"])
    return {
        chunk_id: (document or "", dict(metadata or {}))
        for chunk_id, document, metadata in zip(
            records["ids"], records["documents"] or [], records["metadatas"] or [], strict=True
        )
    }


def build_result(
    candidate: FusedCandidate,
    chunk: tuple[str, dict[str, MetadataValue]],
    rerank_score: float,
) -> SearchResult:
    text, metadata = chunk
    return SearchResult(
        chunk_id=candidate.chunk_id,
        text=text,
        doc_id=str(metadata["doc_id"]),
        file_name=str(metadata["file_name"]) if "file_name" in metadata else None,
        page_start=int(metadata["page_start"]),
        page_end=int(metadata["page_end"]),
        heading_path=str(metadata["heading_path"]),
        extract_conf=float(metadata["extract_conf"]),
        doc_type=metadata.get("doc_type"),
        course_code=metadata.get("course_code"),
        module_no=metadata.get("module_no"),
        ingested_at=metadata.get("ingested_at"),
        bm25_rank=candidate.bm25_rank,
        vector_rank=candidate.vector_rank,
        rrf_score=candidate.rrf_score,
        rerank_score=rerank_score,
    )


def rerank_candidates(
    query: str, candidates: list[FusedCandidate], services: SearchServices
) -> list[SearchResult]:
    chunks = fetch_chunks(services.store, [candidate.chunk_id for candidate in candidates])
    present = [candidate for candidate in candidates if candidate.chunk_id in chunks]
    texts = [chunks[candidate.chunk_id][0] for candidate in present]
    scores = services.reranker.score(query, texts)
    results = [
        build_result(candidate, chunks[candidate.chunk_id], score)
        for candidate, score in zip(present, scores, strict=True)
    ]
    results.sort(key=lambda result: (-result.rerank_score, -result.rrf_score, result.chunk_id))
    return results


def search(
    query: str, scope: SearchScope, settings: Settings, services: SearchServices
) -> list[SearchResult]:
    if services.store.model_mismatch_warning:
        raise RetrievalError(services.store.model_mismatch_warning)
    if not query.strip():
        return []
    config = settings.retrieve
    where = scope_filter(scope)
    bm25_ids = [hit.chunk_id for hit in services.bm25.search(query, config.top_k_each, where)]
    vector_ids = vector_search(services, query, config.top_k_each, where)
    candidates = rrf_fuse(bm25_ids, vector_ids, config.rrf_k)
    if not candidates:
        return []
    results = rerank_candidates(query, candidates, services)[: config.rerank_keep]
    if not results or results[0].rerank_score < config.rerank_threshold:
        logger.info("No chunk passed rerank threshold for query %r", query)
        return []
    return results
