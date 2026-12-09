import logging
import re
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import Settings
from src.index.store import ChromaStore
from src.ingest.chunk import ChunkRecord
from src.llm.client import ChatMessage
from src.rules.store import RuleRow

logger = logging.getLogger(__name__)

WHITESPACE = re.compile(r"\s+")


class ChatClient(Protocol):
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str: ...


class ExtractedRule(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    rule_type: str
    exam_name: str | None = None
    value: str = Field(min_length=1)
    unit: str | None = None


class RuleExtraction(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    rules: list[ExtractedRule]


def collapse(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip().lower()


def value_in_chunk(value: str, chunk_text: str) -> bool:
    pattern = rf"(?<![\d.]){re.escape(collapse(value))}(?!\d|\.\d)"
    return re.search(pattern, collapse(chunk_text)) is not None


def read_chunk(chunk: ChunkRecord, client: ChatClient, settings: Settings) -> list[ExtractedRule]:
    system = settings.rules.prompt.format(rule_types=", ".join(settings.rules.rule_types))
    messages = [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=chunk.text),
    ]
    reply = client.chat(messages, response_format=RuleExtraction.model_json_schema())
    try:
        return RuleExtraction.model_validate_json(reply).rules
    except ValidationError as error:
        logger.warning("Rule reply for chunk %s is not valid, skipped: %s", chunk.chunk_id, error)
        return []


def to_row(
    found: ExtractedRule, chunk: ChunkRecord, course_code: str | None, ingested_at: str
) -> RuleRow:
    return RuleRow(
        course_code=course_code,
        rule_type=found.rule_type,
        exam_name=found.exam_name,
        value=found.value.strip(),
        unit=found.unit,
        source_doc_id=chunk.doc_id,
        source_chunk_id=chunk.chunk_id,
        page=chunk.page_start,
        ingested_at=ingested_at,
    )


def extract_rules(
    chunks: list[ChunkRecord],
    course_code: str | None,
    ingested_at: str,
    client: ChatClient,
    store: ChromaStore,
    settings: Settings,
) -> list[RuleRow]:
    in_index = store.existing_chunk_ids([chunk.chunk_id for chunk in chunks])
    rows: list[RuleRow] = []
    for chunk in chunks:
        if chunk.chunk_id not in in_index:
            logger.warning("Chunk %s is not in the index, no rules read from it", chunk.chunk_id)
            continue
        for found in read_chunk(chunk, client, settings):
            if found.rule_type not in settings.rules.rule_types:
                logger.warning("Dropped rule of unknown type %s", found.rule_type)
            elif not value_in_chunk(found.value, chunk.text):
                logger.warning(
                    "Dropped %s %r: not in chunk %s", found.rule_type, found.value, chunk.chunk_id
                )
            else:
                rows.append(to_row(found, chunk, course_code, ingested_at))
    return list(dict.fromkeys(rows))


def wants_rules(doc_type: str, settings: Settings) -> bool:
    return doc_type in settings.rules.doc_types
