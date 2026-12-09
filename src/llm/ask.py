import logging
from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.data.db import Database
from src.data.tools import (
    Caller,
    DataTarget,
    get_enrolled_courses,
    get_rules,
    target_student,
)
from src.errors import LlmError
from src.ingest.classify import DocType
from src.ingest.courses import Course
from src.llm.answer import (
    AnswerResult,
    ChatClient,
    DataResult,
    data_only_reply,
    fixed_reply,
    fixed_route_reply,
    generate_answer,
    run_data_tools,
)
from src.llm.answer_stream import AnswerSink, answer_client
from src.llm.class_answer import class_marks_answer, is_class_route
from src.llm.marks_reply import (
    NO_COURSES,
    partial_marks_reply,
    python_grades_reply,
    python_marks_reply,
)
from src.llm.pass_answer import calc_answer, needs_rules, rule_chunk_ids
from src.llm.prompts import ASK_WHICH_COURSE, NO_INFO
from src.llm.rewrite import Turn, confirmed_course, rewrite_question
from src.llm.router import DATA_INTENTS, Intent, Route, data_tools, route_question
from src.retrieve.search import SearchResult, SearchScope, SearchServices, search
from src.rules.store import RuleRow

logger = logging.getLogger(__name__)

DOC_TYPES_BY_INTENT: dict[Intent, list[DocType]] = {
    "rules": ["rules", "circular"],
    "syllabus": ["syllabus"],
    "course_info": ["syllabus"],
    "calendar": ["calendar", "circular"],
    "pyq": ["pyq"],
}
RULE_DOC_TYPES: list[DocType] = sorted(DOC_TYPES_BY_INTENT["rules"])
COURSE_SCOPED_INTENTS: set[Intent] = {"syllabus", "course_info", "pyq"}
TOPIC_INTENTS: set[Intent] = {"syllabus", "pyq"}


@dataclass(frozen=True)
class AskServices:
    search: SearchServices
    client: ChatClient
    courses: list[Course]
    database: Database | None = None
    answer_sink: AnswerSink | None = None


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


def cited_sources(
    answer: AnswerResult, chunks: list[SearchResult], rules: list[RuleRow] | None = None
) -> list[SearchResult]:
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    rule_ids = set(rule_chunk_ids(rules or []))
    unknown_ids = [
        chunk_id
        for chunk_id in answer.cited_chunk_ids
        if chunk_id not in chunk_by_id and chunk_id not in rule_ids
    ]
    if unknown_ids:
        raise LlmError(f"Answer cites chunks that were not supplied: {unknown_ids}")
    return [chunk_by_id[i] for i in answer.cited_chunk_ids if i in chunk_by_id]


def rule_searches(
    full_question: str, course_code: str, settings: Settings
) -> list[tuple[str, SearchScope]]:
    rule_scope = SearchScope(doc_type=RULE_DOC_TYPES)
    syllabus_scope = SearchScope(doc_type="syllabus", course_code=course_code)
    rule_queries = [full_question, *settings.retrieve.rule_queries]
    syllabus_queries = [full_question, settings.retrieve.rule_syllabus_query]
    return [
        *((query, rule_scope) for query in rule_queries),
        *((query, syllabus_scope) for query in syllabus_queries),
    ]


def search_rule_chunks(
    full_question: str, course_code: str, settings: Settings, services: AskServices
) -> list[SearchResult]:
    found: dict[str, SearchResult] = {}
    keep = settings.retrieve.rule_keep_per_query
    for query, scope in rule_searches(full_question, course_code, settings):
        logger.info(
            "Searching rules for %r with scope %s", query, scope.model_dump(exclude_none=True)
        )
        for chunk in search(query, scope, settings, services.search)[:keep]:
            found.setdefault(chunk.chunk_id, chunk)
    return list(found.values())


def search_route_chunks(
    full_question: str, route: Route, settings: Settings, services: AskServices
) -> list[SearchResult]:
    if not document_intents(route):
        return []
    scope = search_scope(route)
    query = search_query(full_question, route)
    logger.info("Searching %r with scope %s", query, scope.model_dump(exclude_none=True))
    return search(query, scope, settings, services.search)


def calc_chunks(
    full_question: str, route: Route, course_code: str, settings: Settings, services: AskServices
) -> list[SearchResult]:
    rule_chunks = search_rule_chunks(full_question, course_code, settings, services)
    other_intents = [intent for intent in route.intents if intent != "rules"]
    other_route = route.model_copy(update={"intents": other_intents})
    route_chunks = search_route_chunks(full_question, other_route, settings, services)
    merged = {chunk.chunk_id: chunk for chunk in [*rule_chunks, *route_chunks]}
    return list(merged.values())


def data_target(route: Route) -> DataTarget:
    return DataTarget(
        student_id=route.student_id,
        other_student=route.relational,
        word_mention=route.word_mention,
    )


def access_refusal(
    route: Route, caller: Caller | None, database: Database | None
) -> AnswerResult | None:
    if not route.needs_data or caller is None or database is None:
        return None
    resolved = target_student(database, caller, data_target(route))
    if resolved.reply is None:
        return None
    return fixed_reply(resolved.reply)


def data_course_codes(route: Route, caller: Caller, database: Database) -> list[str]:
    if route.all_courses:
        return get_enrolled_courses(database, caller, data_target(route)).course_codes
    if route.course_codes:
        return route.course_codes
    return [route.course_code] if route.course_code else []


def student_data(
    route: Route, caller: Caller | None, database: Database | None
) -> list[DataResult]:
    if caller is None or database is None:
        return []
    tools = data_tools(route)
    results: list[DataResult] = []
    for course_code in data_course_codes(route, caller, database):
        results.extend(run_data_tools(tools, database, caller, course_code, data_target(route)))
    return results


def shown_owner(route: Route, caller: Caller | None, database: Database | None) -> str | None:
    if caller is None or database is None or caller.role != "admin":
        return None
    return target_student(database, caller, data_target(route)).student_id


def computed_reply(
    route: Route,
    data: list[DataResult],
    question: str,
    services: AskServices,
    settings: Settings,
    owner: str | None = None,
) -> AnswerResult | None:
    names = {course.code: course.name for course in services.courses}
    marks = partial_marks_reply(route, data, names, question, settings, owner)
    marks = marks or python_marks_reply(route, data, names, question, settings, owner)
    return marks or python_grades_reply(route, data)


def early_reply(
    route: Route, data: list[DataResult], computed: AnswerResult | None = None
) -> AnswerResult | None:
    if computed is not None:
        return computed
    blocked = next((result.reply for result in data if result.blocked), None)
    if blocked is not None:
        return fixed_reply(blocked)
    asks_course = route.needs_data and route.course_code is None
    if asks_course and not route.all_courses and not route.course_codes:
        logger.info("Data intents %s with no course: asking which course", route.intents)
        return fixed_reply(ASK_WHICH_COURSE)
    if not document_intents(route) and not data:
        logger.info("Only data intents %s with no caller: no data", route.intents)
        return fixed_reply(NO_INFO)
    only_rules = set(document_intents(route)) <= {"rules"}
    if only_rules and data and all(result.reply for result in data):
        logger.info("Rules or data question with fixed data replies only: skipping search")
        return data_only_reply(data)
    return None


def no_courses_reply(
    route: Route, data: list[DataResult], caller: Caller | None, database: Database | None
) -> AnswerResult | None:
    if route.all_courses and not data and caller is not None and database is not None:
        return fixed_reply(NO_COURSES)
    return None


def route_follow_up(
    question: str, turns: list[Turn], services: AskServices, settings: Settings
) -> tuple[str, Route]:
    confirmed = confirmed_course(question, turns)
    if confirmed is None:
        full_question = rewrite_question(question, turns, services.client, settings)
        return full_question, route_question(
            full_question, services.client, services.courses, settings
        )
    full_question = turns[-1].question
    route = route_question(full_question, services.client, services.courses, settings)
    if route.course_code == confirmed:
        logger.info("Student confirmed %s: answering '%s'", confirmed, full_question)
        route = route.model_copy(update={"reply": None})
    return full_question, route


def answer_question(
    question: str,
    turns: list[Turn],
    today: date,
    services: AskServices,
    settings: Settings,
    caller: Caller | None = None,
) -> AskReply:
    full_question, route = route_follow_up(question, turns, services, settings)
    fixed = fixed_route_reply(route)
    if fixed is None and is_class_route(route):
        answer = class_marks_answer(
            full_question, route, today, services.client, caller, services.database
        )
        return AskReply(question=full_question, route=route, answer=answer, sources=[])
    fixed = fixed or access_refusal(route, caller, services.database)
    data = [] if fixed is not None else student_data(route, caller, services.database)
    fixed = fixed or no_courses_reply(route, data, caller, services.database)
    owner = shown_owner(route, caller, services.database)
    computed = computed_reply(route, data, full_question, services, settings, owner)
    fixed = fixed or early_reply(route, data, computed)
    if fixed is not None:
        return AskReply(question=full_question, route=route, answer=fixed, sources=[])
    rules: list[RuleRow] = []
    if needs_rules(data) and route.course_code is not None:
        chunks = calc_chunks(full_question, route, route.course_code, settings, services)
        if services.database is not None:
            rules = get_rules(services.database, route.course_code)
        answer = calc_answer(full_question, chunks, today, services.client, settings, data, rules)
    else:
        chunks = search_route_chunks(full_question, route, settings, services)
        concept_possible = concept_allowed(route) and not data
        client = answer_client(services.client, services.answer_sink, concept_possible)
        answer = generate_answer(
            full_question, chunks, today, client, settings, concept_allowed(route), data
        )
    return AskReply(
        question=full_question,
        route=route,
        answer=answer,
        sources=cited_sources(answer, chunks, rules),
    )
