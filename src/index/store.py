import logging

import chromadb
from chromadb.api.types import Where
from chromadb.config import Settings as ChromaSettings

from src.config import Settings
from src.errors import IndexStoreError
from src.ingest.chunk import ChunkRecord

logger = logging.getLogger(__name__)

COLLECTION_NAME = "chunks"
MODEL_NAME_KEY = "embedding_model"
MetadataValue = str | int | float | bool
MetadataFilter = dict[str, MetadataValue | list[MetadataValue]]


def chroma_condition(key: str, value: MetadataValue | list[MetadataValue]) -> Where:
    if isinstance(value, list):
        return {key: {"$in": value}}
    return {key: {"$eq": value}}


def chroma_where(where: MetadataFilter) -> Where | None:
    conditions: list[Where] = [chroma_condition(key, value) for key, value in where.items()]
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def chunk_metadata(chunk: ChunkRecord) -> dict[str, MetadataValue]:
    fields = chunk.model_dump(exclude={"chunk_id", "text"})
    return {key: value for key, value in fields.items() if value is not None}


class ChromaStore:
    def __init__(self, settings: Settings, embedding_model: str) -> None:
        self.embedding_model = embedding_model
        self.client = chromadb.PersistentClient(
            path=settings.paths.chroma,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.open_collection()
        self.max_batch_size = self.client.get_max_batch_size()
        self.model_mismatch_warning = self.find_model_mismatch()
        if self.model_mismatch_warning:
            logger.warning(self.model_mismatch_warning)

    def open_collection(self) -> chromadb.Collection:
        return self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={MODEL_NAME_KEY: self.embedding_model},
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

    def reset(self) -> None:
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.open_collection()
        self.model_mismatch_warning = None
        logger.info("Reset %s for embedding model %s", COLLECTION_NAME, self.embedding_model)

    def find_model_mismatch(self) -> str | None:
        stored_model = (self.collection.metadata or {}).get(MODEL_NAME_KEY)
        if stored_model == self.embedding_model:
            return None
        return (
            f"Index was built with embedding model {stored_model!r} but config uses "
            f"{self.embedding_model!r}. Reindex all documents."
        )

    def check_upsert(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        if self.model_mismatch_warning:
            raise IndexStoreError(self.model_mismatch_warning)
        if len(chunks) != len(embeddings):
            raise IndexStoreError(f"Got {len(chunks)} chunks but {len(embeddings)} embeddings")

    def upsert(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        self.check_upsert(chunks, embeddings)
        for start in range(0, len(chunks), self.max_batch_size):
            batch = chunks[start : start + self.max_batch_size]
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=embeddings[start : start + self.max_batch_size],
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk_metadata(chunk) for chunk in batch],
            )
        if chunks:
            logger.info("Upserted %d chunks into %s", len(chunks), COLLECTION_NAME)

    def delete_doc(self, doc_id: str) -> int:
        chunk_ids = self.collection.get(where={"doc_id": doc_id}, include=[])["ids"]
        if chunk_ids:
            self.collection.delete(ids=chunk_ids)
        logger.info("Deleted %d chunks of doc %s from %s", len(chunk_ids), doc_id, COLLECTION_NAME)
        return len(chunk_ids)

    def has_doc(self, doc_id: str) -> bool:
        return bool(self.collection.get(where={"doc_id": doc_id}, include=[], limit=1)["ids"])

    def replace_doc(
        self, doc_id: str, chunks: list[ChunkRecord], embeddings: list[list[float]]
    ) -> None:
        other_docs = {chunk.doc_id for chunk in chunks} - {doc_id}
        if other_docs:
            raise IndexStoreError(
                f"Chunks for doc {doc_id} include other docs: {sorted(other_docs)}"
            )
        old_ids = set(self.collection.get(where={"doc_id": doc_id}, include=[])["ids"])
        self.upsert(chunks, embeddings)
        stale_ids = sorted(old_ids - {chunk.chunk_id for chunk in chunks})
        if stale_ids:
            self.collection.delete(ids=stale_ids)
            logger.info("Deleted %d stale chunks of doc %s", len(stale_ids), doc_id)

    def existing_chunk_ids(self, chunk_ids: list[str]) -> set[str]:
        if not chunk_ids:
            return set()
        return set(self.collection.get(ids=chunk_ids, include=[])["ids"])

    def count(self) -> int:
        return self.collection.count()
