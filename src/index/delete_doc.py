import logging
import sqlite3

from pydantic import BaseModel, ConfigDict

from src.data.db import Database
from src.errors import DatabaseError
from src.index.bm25 import BM25Index
from src.index.store import ChromaStore

logger = logging.getLogger(__name__)

DELETE_DOCUMENT = "DELETE FROM documents WHERE doc_id = ?"


class DeleteResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    chunks_deleted: int
    document_deleted: bool


def delete_document_row(database: Database, doc_id: str) -> bool:
    try:
        return database.connection.execute(DELETE_DOCUMENT, (doc_id,)).rowcount > 0
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot delete document row of {doc_id}: {error}") from error


def delete_document(
    doc_id: str, database: Database, store: ChromaStore, bm25: BM25Index
) -> DeleteResult:
    chunks_deleted = store.delete_doc(doc_id)
    document_deleted = delete_document_row(database, doc_id)
    bm25.rebuild()
    logger.info(
        "Deleted doc %s: %d chunks, document row %s", doc_id, chunks_deleted, document_deleted
    )
    return DeleteResult(
        doc_id=doc_id, chunks_deleted=chunks_deleted, document_deleted=document_deleted
    )
