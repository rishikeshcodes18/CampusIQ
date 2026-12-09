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

logger = logging.getLogger(__name__)

Intent = Literal[
    "rules", "syllabus", "calendar", "pyq", "marks", "grades", "class_marks", "out_of_scope"
]
DataTool = Literal["marks", "pass_check", "grade_outlook"]
DATA_INTENTS = {"marks", "grades"}
NULL_WORDS = {"null", "none", ""}

ROUTER_SYSTEM = (
    "You route student questions for a college assistant. Do not answer the question.\n"
    "Pick every intent that applies:\n"
    "- rules: college regulations, attendance, pass rules, exams policy, fees, conduct\n"
    "- syllabus: course content, modules, topics, textbooks, where a topic is taught\n"
    "- calendar: dates, holidays, exam schedule, semester start or end\n"
    "- pyq: previous year question papers\n"
    "- marks: a student's marks or scores\n"
    "- grades: a student's grades or GPA\n"
    "- class_marks: marks of a whole class or of all students in one exam, such as a class "
    "average, a highest or a lowest score. Not for one student's own marks\n"
    "- out_of_scope: anything else, including general knowledge. Never combine it with others\n"
    "A question can have more than one intent. 'Will I pass X?' is rules and marks.\n"
    "'What grade did I get in X?' is grades only.\n"
    "'What is the class average of CAT1 in X?' is class_marks only, with no rules.\n"
    "'How many students failed CAT1 in X?' is class_marks and rules.\n"
    "'What is the minimum mark to pass a course?' is rules only: it does not ask about "
    "the asker's own marks.\n"
    "A question that names one student id is about that student, not class_marks.\n"
    "A question that asks what a subject topic is, or asks to explain, define or describe it "
    "(for example 'What is deadlock?'), is syllabus, not out_of_scope.\n"
    "course: the course name, short name or code exactly as the student wrote it, from "
    "anywhere in the question (for example 'DBMS', 'OS lab' or 'BCSE302L'), or null.\n"
    "module_no: the module number if the student named one, or null.\n"
    "topic: only when the question asks what a subject topic is or asks to explain, define or "
    "describe it, the topic in a few words without question words (for example 'deadlock'), "
    "else null.\n"
    "student_id: a student id written in the question (for example '2023CSE0001'), copied "
    "exactly, or null.\n"
    "exam: the exam name exactly as written (for example 'CAT1', 'CAT2', 'DA', 'FAT', "
    "'QUIZ' or 'LAB'), or null. A course name is never an exam.\n"
    "class_name: the class name exactly as written (for example 'CSE-A'), or null.\n"
    "other_student: true when the question asks about the marks or grades of someone other "
    "than the person asking (a friend, a classmate or a named person), "
    "else false.\n"
    "Reply with JSON only: "
    '{"intents": ["<intent>", ...], "course": "<text>" or null, "module_no": <int> or null, '
    '"topic": "<text>" or null, "student_id": "<text>" or null, "exam": "<text>" or null, '
    '"class_name": "<text>" or null, "other_student": <true or false>}'
)

ROUTER_RETRY = "Your last reply was rejected: {reason}. Reply again with JSON only."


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


def route_question(
    question: str, client: ChatClient, courses: list[Course], settings: Settings
) -> Route:
    parsed = request_route(client, question)
    if parsed is None:
        return Route(
            intents=[], course_code=None, module_no=None, needs_data=False, reply=CANT_ANSWER
        )
    intents = one_student_intents(list(dict.fromkeys(parsed.intents)), parsed.student_id)
    course_code = (
        match_course_code(parsed.course, courses, settings, fuzzy_codes=True)
        if parsed.course
        else None
    )
    return Route(
        intents=intents,
        course_code=course_code,
        module_no=parsed.module_no,
        needs_data=any(intent in DATA_INTENTS for intent in intents),
        reply=ask_course_reply(parsed.course, course_code, courses),
        topic=parsed.topic or None,
        student_id=parsed.student_id or None,
        other_student=parsed.other_student,
        exam_name=parsed.exam or None,
        class_name=parsed.class_name or None,
    )
