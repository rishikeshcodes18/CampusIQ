import logging
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError, field_validator

from src.config import Settings
from src.ingest.courses import (
    Course,
    alias_map,
    compact_code,
    match_course_code,
    normalize_name,
)
from src.llm.client import ChatMessage
from src.llm.prompts import ASK_COURSE, CANT_ANSWER
from src.llm.question_words import (
    asks_all_courses,
    has_marks_word,
    has_personal_marker,
    has_relational_phrase,
    is_not_a_person,
    keeps_data_intents,
    named_course_codes,
    question_tokens,
    with_config_aliases,
)
from src.llm.reply_type import ReplyType, pick_reply_type
from src.llm.router_prompt import ROUTER_RETRY, ROUTER_SYSTEM

logger = logging.getLogger(__name__)

Intent = Literal[
    "rules",
    "syllabus",
    "course_info",
    "calendar",
    "pyq",
    "marks",
    "grades",
    "class_marks",
    "out_of_scope",
]
DataTool = Literal["marks", "pass_check", "grade_outlook"]
DATA_INTENTS = {"marks", "grades"}
GATED_INTENTS = {"marks", "grades", "class_marks"}
NULL_WORDS = {"null", "none", ""}


class ChatClient(Protocol):
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str: ...


class RouterReply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    intents: list[Intent] = Field(min_length=1)
    course: str | None = None
    module_no: PositiveInt | None = None
    topic: str | None = None
    student_id: str | None = None
    exam: str | None = None
    class_name: str | None = None
    other_student: bool = False

    @field_validator("intents")
    @classmethod
    def out_of_scope_stands_alone(cls, intents: list[Intent]) -> list[Intent]:
        if "out_of_scope" in intents and len(set(intents)) > 1:
            raise ValueError("out_of_scope cannot be combined with other intents")
        return intents

    @field_validator("course", "topic", "student_id", "exam", "class_name")
    @classmethod
    def null_word_is_none(cls, value: str | None) -> str | None:
        if value is not None and value.lower() in NULL_WORDS:
            return None
        return value


class Route(BaseModel):
    model_config = ConfigDict(frozen=True)

    intents: list[Intent]
    course_code: str | None
    module_no: int | None
    needs_data: bool
    reply: str | None
    topic: str | None = None
    student_id: str | None = None
    other_student: bool = False
    exam_name: str | None = None
    class_name: str | None = None
    course_codes: list[str] = []
    all_courses: bool = False
    relational: bool = False
    word_mention: bool = False
    reply_type: ReplyType = "mark"


def parse_router_reply(reply: str) -> RouterReply | str:
    try:
        return RouterReply.model_validate_json(reply)
    except ValidationError as error:
        return f"reply is not valid router JSON ({error.error_count()} errors)"


def request_route(client: ChatClient, question: str) -> RouterReply | None:
    schema = RouterReply.model_json_schema()
    messages = [
        ChatMessage(role="system", content=ROUTER_SYSTEM),
        ChatMessage(role="user", content=question),
    ]
    reply = client.chat(messages, response_format=schema)
    parsed = parse_router_reply(reply)
    if isinstance(parsed, RouterReply):
        return parsed
    logger.warning("Router reply rejected, retrying once: %s", parsed)
    retry_messages = [
        *messages,
        ChatMessage(role="assistant", content=reply),
        ChatMessage(role="user", content=ROUTER_RETRY.format(reason=parsed)),
    ]
    retried = parse_router_reply(client.chat(retry_messages, response_format=schema))
    if isinstance(retried, RouterReply):
        return retried
    logger.warning("Router reply rejected after retry: %s", retried)
    return None


def is_exact_mention(mention: str, course: Course) -> bool:
    return (
        compact_code(mention) == course.code
        or alias_map([course]).get(normalize_name(mention)) == course.code
    )


def ask_course_reply(mention: str | None, code: str | None, courses: list[Course]) -> str | None:
    if mention is None or code is None:
        return None
    course = next(course for course in courses if course.code == code)
    if is_exact_mention(mention, course):
        return None
    logger.info("Course mention '%s' is a fuzzy match for %s: asking back", mention, code)
    return ASK_COURSE.format(course_name=course.name, course_code=course.code)


def data_tools(route: Route) -> list[DataTool]:
    tools: list[DataTool] = []
    if "marks" in route.intents:
        tools.append("pass_check" if "rules" in route.intents else "marks")
    if "grades" in route.intents:
        tools.append("grade_outlook")
    return tools


def one_student_intents(intents: list[Intent], student_id: str | None) -> list[Intent]:
    if student_id is None or "class_marks" not in intents:
        return intents
    logger.info("Question names student %s: dropping class_marks", student_id)
    kept: list[Intent] = [intent for intent in intents if intent != "class_marks"]
    return kept if any(intent in DATA_INTENTS for intent in kept) else [*kept, "marks"]


def catalog_intents(
    intents: list[Intent], topic: str | None, course_code: str | None
) -> list[Intent]:
    if "syllabus" not in intents or topic or course_code is None:
        return intents
    logger.info("Syllabus question names %s and no topic: treating it as course_info", course_code)
    return list(
        dict.fromkeys("course_info" if intent == "syllabus" else intent for intent in intents)
    )


def target_hinted(
    parsed: RouterReply,
    intents: list[Intent],
    course_code: str | None,
    courses: list[Course],
    settings: Settings,
) -> bool:
    mention = parsed.student_id
    person = mention is not None and not is_not_a_person(mention, courses, settings)
    class_hint = "class_marks" in intents and bool(parsed.exam or parsed.class_name)
    return course_code is not None or person or class_hint


def gated_intents(
    intents: list[Intent],
    question: str,
    courses: list[Course],
    settings: Settings,
    hinted: bool = False,
) -> list[Intent]:
    if not GATED_INTENTS.intersection(intents) or keeps_data_intents(
        question, courses, settings, hinted
    ):
        return intents
    logger.info("Question has no personal marks marker and names no course: demoting %s", intents)
    kept: list[Intent] = [intent for intent in intents if intent not in GATED_INTENTS]
    return kept or ["rules"]


def marks_only_intents(
    intents: list[Intent], reply_type: ReplyType, question: str, settings: Settings
) -> list[Intent]:
    asks_marks = has_marks_word(question_tokens(question), settings)
    if (
        "grades" in intents
        and reply_type != "grade"
        and asks_marks
        and set(intents) <= DATA_INTENTS
    ):
        return ["marks"]
    return intents


def asks_other_student(parsed: RouterReply, question: str, settings: Settings) -> bool:
    if has_relational_phrase(question, settings):
        return True
    unnamed_flag = parsed.other_student and not parsed.student_id
    return unnamed_flag and not has_personal_marker(question_tokens(question), settings)


def single_data_intent(intents: list[Intent]) -> bool:
    return len(intents) == 1 and intents[0] in DATA_INTENTS


class CourseScope(BaseModel):
    model_config = ConfigDict(frozen=True)

    course_code: str | None
    course_codes: list[str]
    all_courses: bool


def course_scope(
    question: str,
    intents: list[Intent],
    course_code: str | None,
    courses: list[Course],
    settings: Settings,
) -> CourseScope:
    if not any(intent in DATA_INTENTS for intent in intents):
        return CourseScope(course_code=course_code, course_codes=[], all_courses=False)
    named = named_course_codes(question, courses, settings)
    only_data = single_data_intent(intents)
    if only_data and len(named) > 1:
        return CourseScope(course_code=named[0], course_codes=named, all_courses=False)
    if only_data and not named and course_code is None and asks_all_courses(question, settings):
        return CourseScope(course_code=None, course_codes=[], all_courses=True)
    if course_code is None and len(named) == 1:
        course_code = named[0]
    return CourseScope(course_code=course_code, course_codes=[], all_courses=False)


def route_question(
    question: str, client: ChatClient, courses: list[Course], settings: Settings
) -> Route:
    parsed = request_route(client, question)
    if parsed is None:
        return Route(
            intents=[], course_code=None, module_no=None, needs_data=False, reply=CANT_ANSWER
        )
    courses = with_config_aliases(courses, settings)
    course_code = (
        match_course_code(parsed.course, courses, settings, fuzzy_codes=True)
        if parsed.course
        else None
    )
    intents = one_student_intents(list(dict.fromkeys(parsed.intents)), parsed.student_id)
    intents = catalog_intents(intents, parsed.topic, course_code)
    hinted = target_hinted(parsed, intents, course_code, courses, settings)
    intents = gated_intents(intents, question, courses, settings, hinted)
    reply_type = pick_reply_type(question, settings)
    intents = marks_only_intents(intents, reply_type, question, settings)
    scope = course_scope(question, intents, course_code, courses, settings)
    mention = parsed.student_id or None
    return Route(
        intents=intents,
        course_code=scope.course_code,
        module_no=parsed.module_no,
        needs_data=any(intent in DATA_INTENTS for intent in intents),
        reply=None if scope.all_courses else ask_course_reply(parsed.course, course_code, courses),
        topic=parsed.topic or None,
        student_id=mention,
        other_student=parsed.other_student,
        exam_name=parsed.exam or None,
        class_name=parsed.class_name or None,
        course_codes=scope.course_codes,
        all_courses=scope.all_courses,
        relational=asks_other_student(parsed, question, settings),
        word_mention=mention is not None and is_not_a_person(mention, courses, settings),
        reply_type=reply_type,
    )
