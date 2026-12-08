import logging
from datetime import date
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import Settings
from src.llm.client import ChatMessage
from src.llm.prompts import (
    CANT_ANSWER,
    CONCEPT_LOCATION,
    NO_INFO,
    OUT_OF_SCOPE,
    SCAN_WARNING,
    answer_messages,
    citation_retry_message,
)
from src.llm.router import Route
from src.retrieve.search import SearchResult

logger = logging.getLogger(__name__)


class ChatClient(Protocol):
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str: ...


class LlmAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(min_length=1)
    concept_question: bool = False


class AnswerResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    cited_chunk_ids: list[str]
    warnings: list[str]
    answered: bool


def parse_answer(reply: str, allowed_ids: set[str]) -> LlmAnswer | str:
    try:
        parsed = LlmAnswer.model_validate_json(reply)
    except ValidationError as error:
        return f"reply is not valid answer JSON ({error.error_count()} errors)"
    unknown = [chunk_id for chunk_id in parsed.cited_chunk_ids if chunk_id not in allowed_ids]
    if unknown:
        return f"cited chunk_ids that were not supplied: {', '.join(unknown)}"
    return parsed


def scan_warnings(
    cited_ids: list[str], chunks: list[SearchResult], settings: Settings
) -> list[str]:
    conf_by_id = {chunk.chunk_id: chunk.extract_conf for chunk in chunks}
    warn_below = settings.confidence.ocr_warn_below
    if any(conf_by_id[chunk_id] < warn_below for chunk_id in cited_ids):
        return [SCAN_WARNING]
    return []


def fixed_reply(text: str) -> AnswerResult:
    return AnswerResult(text=text, cited_chunk_ids=[], warnings=[], answered=False)


def fixed_route_reply(route: Route) -> AnswerResult | None:
    if route.reply is not None:
        return fixed_reply(route.reply)
    if "out_of_scope" in route.intents:
        return fixed_reply(OUT_OF_SCOPE)
    return None


def page_label(chunk: SearchResult) -> str:
    if chunk.page_start == chunk.page_end:
        return f"page {chunk.page_start}"
    return f"pages {chunk.page_start}-{chunk.page_end}"


def location_line(chunk: SearchResult) -> str:
    labels = ["PYQ"] if chunk.doc_type == "pyq" else []
    if chunk.course_code:
        labels.append(chunk.course_code)
    if chunk.module_no is not None:
        labels.append(f"Module {chunk.module_no}")
    labels.append(f"{chunk.file_name or chunk.doc_id}, {page_label(chunk)}")
    return "- " + ", ".join(labels)


def concept_location_text(cited_ids: list[str], chunks: list[SearchResult]) -> str:
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    lines = dict.fromkeys(location_line(chunk_by_id[chunk_id]) for chunk_id in cited_ids)
    return CONCEPT_LOCATION.format(locations="\n".join(lines))


def request_answer(
    client: ChatClient, messages: list[ChatMessage], allowed_ids: list[str]
) -> LlmAnswer | None:
    schema = LlmAnswer.model_json_schema()
    reply = client.chat(messages, response_format=schema)
    parsed = parse_answer(reply, set(allowed_ids))
    if isinstance(parsed, LlmAnswer):
        return parsed
    logger.warning("Answer rejected, retrying once: %s", parsed)
    retry_messages = [
        *messages,
        ChatMessage(role="assistant", content=reply),
        citation_retry_message(parsed, allowed_ids),
    ]
    retried = parse_answer(client.chat(retry_messages, response_format=schema), set(allowed_ids))
    if isinstance(retried, LlmAnswer):
        return retried
    logger.warning("Answer rejected after retry: %s", retried)
    return None


def generate_answer(
    question: str,
    chunks: list[SearchResult],
    today: date,
    client: ChatClient,
    settings: Settings,
    concept_allowed: bool = True,
) -> AnswerResult:
    if not chunks:
        return fixed_reply(NO_INFO)
    allowed_ids = [chunk.chunk_id for chunk in chunks]
    parsed = request_answer(client, answer_messages(question, chunks, today), allowed_ids)
    if parsed is None:
        return fixed_reply(CANT_ANSWER)
    cited_ids = list(dict.fromkeys(parsed.cited_chunk_ids))
    is_concept = parsed.concept_question and concept_allowed
    if is_concept:
        logger.info("Concept question: replying with its location only")
    elif parsed.concept_question:
        logger.info("Concept flag ignored: route intents are not topic intents")
    return AnswerResult(
        text=concept_location_text(cited_ids, chunks) if is_concept else parsed.answer,
        cited_chunk_ids=cited_ids,
        warnings=scan_warnings(cited_ids, chunks, settings),
        answered=True,
    )
