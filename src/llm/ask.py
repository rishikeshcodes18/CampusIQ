import logging
from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.errors import LlmError
from src.ingest.classify import DocType
from src.ingest.courses import Course
from src.llm.answer import AnswerResult, ChatClient, fixed_reply, fixed_route_reply, generate_answer
from src.llm.prompts import NO_INFO
from src.llm.rewrite import Turn, rewrite_question
from src.llm.router import DATA_INTENTS, Intent, Route, route_question
from src.retrieve.search import SearchResult, SearchScope, SearchServices, search

logger = logging.getLogger(__name__)

DOC_TYPES_BY_INTENT: dict[Intent, list[DocType]] = {
    "rules": ["rules", "circular"],
    "syllabus": ["syllabus"],
    "calendar": ["calendar", "circular"],
    "pyq": ["pyq"],
}
COURSE_SCOPED_INTENTS: set[Intent] = {"syllabus", "pyq"}
TOPIC_INTENTS: set[Intent] = {"syllabus", "pyq"}


@dataclass(frozen=True)
class AskServices:
    search: SearchServices
    client: ChatClient
    courses: list[Course]


class AskReply(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    route: Route
    answer: AnswerResult
    sources: list[SearchResult]


def document_intents(route: Route) -> list[Intent]:
    return [intent for intent in route.intents if intent not in DATA_INTENTS]


def search_scope(route: Route) -> SearchScope:
    doc_intents = document_intents(route)
    doc_types = sorted(
        {doc_type for intent in doc_intents for doc_type in DOC_TYPES_BY_INTENT[intent]}
    )
    course_scoped = bool(doc_intents) and all(
        intent in COURSE_SCOPED_INTENTS for intent in doc_intents
    )
    return SearchScope(
        doc_type=doc_types or None,
        course_code=route.course_code if course_scoped else None,
        module_no=route.module_no if course_scoped else None,
    )


def concept_allowed(route: Route) -> bool:
    return all(intent in TOPIC_INTENTS for intent in document_intents(route))


def search_query(full_question: str, route: Route) -> str:
    if route.topic and concept_allowed(route):
        return route.topic
    return full_question


def cited_sources(answer: AnswerResult, chunks: list[SearchResult]) -> list[SearchResult]:
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    unknown_ids = [chunk_id for chunk_id in answer.cited_chunk_ids if chunk_id not in chunk_by_id]
    if unknown_ids:
        raise LlmError(f"Answer cites chunks that were not supplied: {unknown_ids}")
    return [chunk_by_id[chunk_id] for chunk_id in answer.cited_chunk_ids]


def answer_question(
    question: str,
    turns: list[Turn],
    today: date,
    services: AskServices,
    settings: Settings,
) -> AskReply:
    full_question = rewrite_question(question, turns, services.client)
    route = route_question(full_question, services.client, services.courses, settings)
    fixed = fixed_route_reply(route)
    if fixed is None and not document_intents(route):
        logger.info("Only data intents %s: no data tools before v0.7", route.intents)
        fixed = fixed_reply(NO_INFO)
    if fixed is not None:
        return AskReply(question=full_question, route=route, answer=fixed, sources=[])
    scope = search_scope(route)
    query = search_query(full_question, route)
    logger.info("Searching %r with scope %s", query, scope.model_dump(exclude_none=True))
    chunks = search(query, scope, settings, services.search)
    answer = generate_answer(
        full_question, chunks, today, services.client, settings, concept_allowed(route)
    )
    return AskReply(
        question=full_question,
        route=route,
        answer=answer,
        sources=cited_sources(answer, chunks),
    )
