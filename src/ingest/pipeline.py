import logging
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.data.db import Database
from src.errors import LlmError
from src.index.embed import Embedder
from src.index.store import ChromaStore
from src.ingest.chunk import ChunkRecord, TokenCounter, chunk_document
from src.ingest.classify import DocClassification, DocType, classify_document
from src.ingest.courses import Course
from src.ingest.extract import PageRecord, extract_pages
from src.ingest.ocr import LineReader, PaddleLineReader, ocr_flagged_pages
from src.ingest.register import (
    DocumentRow,
    choose_ingested_at,
    file_sha256,
    find_document,
    is_unchanged,
    save_document,
    stamp_chunks,
)
from src.llm.client import OllamaClient
from src.rules.extract import extract_rules, wants_rules
from src.rules.store import RuleRow, replace_doc_rules

logger = logging.getLogger(__name__)


@dataclass
class IngestTools:
    settings: Settings
    store: ChromaStore
    embedder: Embedder
    count_tokens: TokenCounter
    courses: list[Course]
    llm_client: OllamaClient | None = None
    ocr_reader: LineReader | None = field(default=None)

    def reader(self) -> LineReader:
        if self.ocr_reader is None:
            self.ocr_reader = PaddleLineReader(self.settings)
        return self.ocr_reader


class IngestOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    doc_id: str
    file_name: str
    skipped: bool
    chunks: int
    rules: int = 0
    classification: DocClassification | None


def read_pages(pdf_path: Path, tools: IngestTools) -> list[PageRecord]:
    pages = extract_pages(pdf_path, tools.settings)
    if any(page.needs_ocr for page in pages):
        pages = ocr_flagged_pages(pdf_path, pages, tools.reader(), tools.settings)
    return pages


def classify_pdf(
    pdf_path: Path, pages: list[PageRecord], tools: IngestTools, doc_type: DocType | None
) -> DocClassification:
    try:
        return classify_document(
            pdf_path.name, pages, tools.courses, tools.settings, doc_type, tools.llm_client
        )
    except LlmError as error:
        logger.warning("Classifier LLM failed for %s, using keywords: %s", pdf_path.name, error)
        return classify_document(pdf_path.name, pages, tools.courses, tools.settings, doc_type)


def preview_classification(pdf_path: Path, tools: IngestTools) -> DocClassification:
    return classify_pdf(pdf_path, read_pages(pdf_path, tools), tools, None)


def read_rules(
    chunks: list[ChunkRecord],
    classification: DocClassification,
    tools: IngestTools,
    ingested_at: str,
) -> list[RuleRow]:
    if not wants_rules(classification.doc_type, tools.settings):
        return []
    if tools.llm_client is None:
        logger.warning(
            "No LLM client: rules of %s not extracted", chunks[0].doc_id if chunks else "doc"
        )
        return []
    return extract_rules(
        chunks,
        classification.course_code,
        ingested_at,
        tools.llm_client,
        tools.store,
        tools.settings,
    )


def ingest_pdf(
    pdf_path: Path, tools: IngestTools, database: Database, doc_type: DocType | None
) -> IngestOutcome:
    doc_id = pdf_path.stem
    file_hash = file_sha256(pdf_path)
    existing = find_document(database, doc_id)
    if is_unchanged(existing, file_hash, doc_type) and tools.store.has_doc(doc_id):
        return IngestOutcome(
            doc_id=doc_id, file_name=pdf_path.name, skipped=True, chunks=0, classification=None
        )
    pages = read_pages(pdf_path, tools)
    classification = classify_pdf(pdf_path, pages, tools, doc_type)
    ingested_at = choose_ingested_at(existing, file_hash)
    chunks = chunk_document(
        doc_id, pdf_path.stem, pages, classification, tools.count_tokens, tools.settings
    )
    chunks = stamp_chunks(chunks, ingested_at)
    embeddings = tools.embedder.embed([chunk.text for chunk in chunks])
    tools.store.replace_doc(doc_id, chunks, embeddings)
    rules = read_rules(chunks, classification, tools, ingested_at)
    save_document(
        database,
        DocumentRow(
            doc_id=doc_id,
            file_name=pdf_path.name,
            file_hash=file_hash,
            doc_type=classification.doc_type,
            course_code=classification.course_code,
            ingested_at=ingested_at,
        ),
    )
    replace_doc_rules(database, doc_id, rules)
    return IngestOutcome(
        doc_id=doc_id,
        file_name=pdf_path.name,
        skipped=False,
        chunks=len(chunks),
        rules=len(rules),
        classification=classification,
    )
