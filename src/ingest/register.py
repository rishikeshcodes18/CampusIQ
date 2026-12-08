import hashlib
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.data.db import Database
from src.errors import DatabaseError
from src.ingest.chunk import ChunkRecord
from src.ingest.classify import DocType

logger = logging.getLogger(__name__)

HASH_READ_BYTES = 1 << 20

SELECT_DOCUMENT = (
    "SELECT doc_id, file_name, file_hash, doc_type, course_code, ingested_at "
    "FROM documents WHERE doc_id = ?"
)
UPSERT_DOCUMENT = (
    "INSERT INTO documents (doc_id, file_name, file_hash, doc_type, course_code, ingested_at) "
    "VALUES (?, ?, ?, ?, ?, ?) "
    "ON CONFLICT (doc_id) DO UPDATE SET file_name = excluded.file_name, "
    "file_hash = excluded.file_hash, doc_type = excluded.doc_type, "
    "course_code = excluded.course_code, ingested_at = excluded.ingested_at"
)


class DocumentRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    file_name: str
    file_hash: str
    doc_type: DocType
    course_code: str | None
    ingested_at: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(HASH_READ_BYTES):
            digest.update(block)
    return digest.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def find_document(database: Database, doc_id: str) -> DocumentRow | None:
    try:
        row = database.connection.execute(SELECT_DOCUMENT, (doc_id,)).fetchone()
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot read document row of {doc_id}: {error}") from error
    return DocumentRow(**dict(row)) if row is not None else None


def save_document(database: Database, document: DocumentRow) -> None:
    values = (
        document.doc_id,
        document.file_name,
        document.file_hash,
        document.doc_type,
        document.course_code,
        document.ingested_at,
    )
    try:
        database.connection.execute(UPSERT_DOCUMENT, values)
        database.connection.commit()
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot save document row of {document.doc_id}: {error}") from error
    logger.info("Saved document %s ingested at %s", document.doc_id, document.ingested_at)


def is_unchanged(existing: DocumentRow | None, file_hash: str, doc_type: DocType | None) -> bool:
    if existing is None or existing.file_hash != file_hash:
        return False
    return doc_type is None or doc_type == existing.doc_type


def choose_ingested_at(existing: DocumentRow | None, file_hash: str) -> str:
    if existing is not None and existing.file_hash == file_hash:
        return existing.ingested_at
    return utc_now_iso()


def stamp_chunks(chunks: list[ChunkRecord], ingested_at: str) -> list[ChunkRecord]:
    return [chunk.model_copy(update={"ingested_at": ingested_at}) for chunk in chunks]
