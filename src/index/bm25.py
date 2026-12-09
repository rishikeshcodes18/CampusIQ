import logging
import re

from pydantic import BaseModel, ConfigDict
from rank_bm25 import BM25Okapi

from src.config import Settings
from src.index.store import ChromaStore, MetadataFilter, MetadataValue

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"\w+")


class BM25Hit(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    score: float
    rank: int


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def matches_value(stored: MetadataValue, wanted: MetadataValue | list[MetadataValue]) -> bool:
    return stored in wanted if isinstance(wanted, list) else stored == wanted


def matches_filter(metadata: dict[str, MetadataValue], where: MetadataFilter) -> bool:
    return all(
        key in metadata and matches_value(metadata[key], value) for key, value in where.items()
    )


class BM25Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    chunk_ids: list[str]
    metadatas: list[dict[str, MetadataValue]]
    index: BM25Okapi | None


class BM25Index:
    def __init__(self, store: ChromaStore, settings: Settings) -> None:
        self.store = store
        self.k1 = settings.retrieve.bm25_k1
        self.b = settings.retrieve.bm25_b
        self.epsilon = settings.retrieve.bm25_epsilon
        self.snapshot = BM25Snapshot(chunk_ids=[], metadatas=[], index=None)
        self.rebuild()

    def rebuild(self) -> None:
        records = self.store.collection.get(include=["documents", "metadatas"])
        chunk_ids = list(records["ids"])
        metadatas = [dict(metadata or {}) for metadata in records["metadatas"] or []]
        documents = records["documents"] or []
        corpus = [tokenize(document or "") for document in documents]
        index = BM25Okapi(corpus, k1=self.k1, b=self.b, epsilon=self.epsilon) if corpus else None
        self.snapshot = BM25Snapshot(chunk_ids=chunk_ids, metadatas=metadatas, index=index)
        logger.info("Built BM25 index with %d chunks", len(chunk_ids))

    def count(self) -> int:
        return len(self.snapshot.chunk_ids)

    def search(self, query: str, top_k: int, where: MetadataFilter | None = None) -> list[BM25Hit]:
        query_tokens = tokenize(query)
        snapshot = self.snapshot
        if snapshot.index is None or not query_tokens:
            return []
        scores = snapshot.index.get_scores(query_tokens)
        term_counts = snapshot.index.doc_freqs
        candidates = [
            (snapshot.chunk_ids[position], float(scores[position]))
            for position in range(len(snapshot.chunk_ids))
            if any(token in term_counts[position] for token in query_tokens)
            and matches_filter(snapshot.metadatas[position], where or {})
        ]
        candidates.sort(key=lambda candidate: (-candidate[1], candidate[0]))
        return [
            BM25Hit(chunk_id=chunk_id, score=score, rank=rank)
            for rank, (chunk_id, score) in enumerate(candidates[:top_k], start=1)
        ]
