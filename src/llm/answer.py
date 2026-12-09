import logging
from datetime import date
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import ErrorDetails

from src.config import Settings
from src.data.db import Database
from src.data.tools import (
    Caller,
    DataTarget,
    GradeResult,
    MarkRow,
    course_grading_type,
    get_grades,
    get_marks,
    normalize_student_id,
    resolve_student,
)
from src.llm.client import ChatMessage
from src.llm.data_text import format_number, marks_text
from src.llm.prompts import (
    CANT_ANSWER,
    CONCEPT_LOCATION,
    NO_INFO,
    OUT_OF_SCOPE,
    RECORDED_GRADE,
    RELATIVE_GRADE,
    WarningKey,
    answer_messages,
    citation_retry_message,
)
from src.llm.router import DataTool, Route
from src.retrieve.search import SearchResult

logger = logging.getLogger(__name__)

MARK_FACT_FIELDS = {"exam_name", "max_marks", "status", "score"}


class ChatClient(Protocol):
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str: ...


class LlmAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(min_length=1)
    concept_question: bool = False


class LlmDataAnswer(LlmAnswer):
    cited_chunk_ids: list[str] = []


class CalcStep(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    label: str = Field(min_length=1)
    expression: str = Field(min_length=1)
    result: str = Field(min_length=1)


class AnswerResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    cited_chunk_ids: list[str]
    warnings: list[WarningKey]
    answered: bool
    steps: list[CalcStep] = []


class DataResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool: DataTool
    course_code: str
    facts: dict[str, Any] = {}
    reply: str | None = None
    blocked: bool = False
    caveats: list[WarningKey] = []
    marks_text: str | None = None
    needs_rules: bool = False
    open_exams: list[str] = []
    named_student_id: str | None = None


def not_held_exams(marks: list[MarkRow]) -> list[str]:
    return [mark.exam_name for mark in marks if mark.score is None and mark.status != "cancelled"]


def admin_named_student(database: Database, caller: Caller, target: DataTarget) -> str | None:
    if caller.role != "admin":
        return None
    return resolve_student(database, target.student_id) or normalize_student_id(target.student_id)


def rules_result(
    tool: DataTool, course_code: str, marks: list[MarkRow], named_student_id: str | None = None
) -> DataResult:
    return DataResult(
        tool=tool,
        course_code=course_code,
        marks_text=f"{course_code}:\n{marks_text(marks)}",
        needs_rules=True,
        caveats=["attendance_not_checked"],
        open_exams=not_held_exams(marks),
        named_student_id=named_student_id,
    )


def blocked_result(tool: DataTool, course_code: str, reply: str | None) -> DataResult:
    return DataResult(tool=tool, course_code=course_code, reply=reply, blocked=True)


def marks_result(
    database: Database, caller: Caller, course_code: str, target: DataTarget
) -> DataResult:
    marks = get_marks(database, caller, course_code, target)
    if marks.status != "ok":
        return blocked_result("marks", course_code, marks.reply)
    rows = [mark.model_dump(include=MARK_FACT_FIELDS) for mark in marks.marks]
    return DataResult(tool="marks", course_code=course_code, facts={"marks": rows})


def graded_result(tool: DataTool, course_code: str, recorded: GradeResult) -> DataResult | None:
    if recorded.status != "ok" or recorded.grade is None or recorded.enrollment is None:
        return None
    semester = recorded.enrollment.semester
    facts = {
        "status": "graded",
        "semester": semester,
        "grade": recorded.grade,
        "grade_points": recorded.grade_points,
    }
    grade = recorded.grade
    if recorded.grade_points is not None:
        grade = f"{grade} (grade points {format_number(recorded.grade_points)})"
    reply = RECORDED_GRADE.format(course_code=course_code, semester=semester, grade=grade)
    return DataResult(tool=tool, course_code=course_code, facts=facts, reply=reply)


def pass_result(
    database: Database, caller: Caller, course_code: str, target: DataTarget
) -> DataResult:
    recorded = get_grades(database, caller, course_code, target)
    graded = graded_result("pass_check", course_code, recorded)
    if graded is not None:
        logger.info("%s already graded: pass check gives the recorded grade", course_code)
        return graded
    marks = get_marks(database, caller, course_code, target)
    if marks.status != "ok":
        return blocked_result("pass_check", course_code, marks.reply)
    named = admin_named_student(database, caller, target)
    return rules_result("pass_check", course_code, marks.marks, named)


def grade_result(
    database: Database, caller: Caller, course_code: str, target: DataTarget
) -> DataResult:
    recorded = get_grades(database, caller, course_code, target)
    if recorded.status != "ok":
        return blocked_result("grade_outlook", course_code, recorded.reply)
    graded = graded_result("grade_outlook", course_code, recorded)
    if graded is None:
        if course_grading_type(database, course_code) == "relative":
            logger.info("Courses table marks %s relative: replying RELATIVE_GRADE", course_code)
            return DataResult(tool="grade_outlook", course_code=course_code, reply=RELATIVE_GRADE)
        logger.info("No grade yet for %s: prediction needs rule chunks", course_code)
        marks = get_marks(database, caller, course_code, target)
        return rules_result("grade_outlook", course_code, marks.marks)
    return graded


DATA_TOOL_RUNNERS = {
    "marks": marks_result,
    "pass_check": pass_result,
    "grade_outlook": grade_result,
}


def run_data_tools(
    tools: list[DataTool],
    database: Database,
    caller: Caller,
    course_code: str,
    target: DataTarget,
) -> list[DataResult]:
    logger.info("Running data tools %s for %s", tools, course_code)
    return [DATA_TOOL_RUNNERS[tool](database, caller, course_code, target) for tool in tools]


def prompt_facts(result: DataResult) -> dict[str, Any]:
    return {"tool": result.tool, "course_code": result.course_code, **result.facts}


def data_caveats(data: list[DataResult]) -> list[WarningKey]:
    return list(dict.fromkeys(caveat for result in data for caveat in result.caveats))


def data_replies(data: list[DataResult]) -> list[str]:
    return list(dict.fromkeys(result.reply for result in data if result.reply is not None))


def replies_without_facts(data: list[DataResult]) -> list[str]:
    return data_replies([result for result in data if not result.facts])


def fact_results(data: list[DataResult]) -> list[DataResult]:
    return [result for result in data if result.facts and not result.needs_rules]


def issue_text(issue: ErrorDetails) -> str:
    field_path = ".".join(str(part) for part in issue["loc"])
    return f"{field_path}: {issue['msg']}" if field_path else issue["msg"]


def parse_answer(
    reply: str,
    allowed_ids: set[str],
    answer_model: type[LlmAnswer] = LlmAnswer,
    context: dict[str, Any] | None = None,
) -> LlmAnswer | str:
    try:
        parsed = answer_model.model_validate_json(reply, context=context)
    except ValidationError as error:
        reasons = "; ".join(dict.fromkeys(issue_text(issue) for issue in error.errors()))
        return f"reply is not valid answer JSON: {reasons}"
    unknown = [chunk_id for chunk_id in parsed.cited_chunk_ids if chunk_id not in allowed_ids]
    if unknown:
        return f"cited chunk_ids that were not supplied: {', '.join(unknown)}"
    leaked = [chunk_id for chunk_id in allowed_ids if chunk_id in parsed.answer]
    if leaked:
        return "answer text must not contain chunk_ids"
    return parsed


def scan_warnings(
    cited_ids: list[str], chunks: list[SearchResult], settings: Settings
) -> list[WarningKey]:
    conf_by_id = {chunk.chunk_id: chunk.extract_conf for chunk in chunks}
    warn_below = settings.confidence.ocr_warn_below
    if any(conf_by_id[chunk_id] < warn_below for chunk_id in cited_ids):
        return ["scan_warning"]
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
    client: ChatClient,
    messages: list[ChatMessage],
    allowed_ids: list[str],
    answer_model: type[LlmAnswer] = LlmAnswer,
    context: dict[str, Any] | None = None,
) -> LlmAnswer | None:
    schema = answer_model.model_json_schema()
    reply = client.chat(messages, response_format=schema)
    parsed = parse_answer(reply, set(allowed_ids), answer_model, context)
    if isinstance(parsed, LlmAnswer):
        return parsed
    logger.warning("Answer rejected, retrying once: %s", parsed)
    retry_messages = [
        *messages,
        ChatMessage(role="assistant", content=reply),
        citation_retry_message(parsed, allowed_ids),
    ]
    retried_reply = client.chat(retry_messages, response_format=schema)
    retried = parse_answer(retried_reply, set(allowed_ids), answer_model, context)
    if isinstance(retried, LlmAnswer):
        return retried
    logger.warning("Answer rejected after retry: %s", retried)
    return None


def data_only_reply(data: list[DataResult]) -> AnswerResult:
    replies = data_replies(data)
    if not replies:
        return fixed_reply(NO_INFO)
    return AnswerResult(
        text="\n\n".join(replies),
        cited_chunk_ids=[],
        warnings=data_caveats(data),
        answered=False,
    )


def generate_answer(
    question: str,
    chunks: list[SearchResult],
    today: date,
    client: ChatClient,
    settings: Settings,
    concept_allowed: bool = True,
    data: list[DataResult] | None = None,
) -> AnswerResult:
    data = data or []
    facts = [prompt_facts(result) for result in fact_results(data)]
    if not chunks and not facts:
        return data_only_reply(data)
    allowed_ids = [chunk.chunk_id for chunk in chunks]
    answer_model = LlmDataAnswer if facts else LlmAnswer
    messages = answer_messages(question, chunks, today, facts)
    parsed = request_answer(client, messages, allowed_ids, answer_model)
    if parsed is None:
        return data_only_reply(data) if data_replies(data) else fixed_reply(CANT_ANSWER)
    cited_ids = list(dict.fromkeys(parsed.cited_chunk_ids))
    is_concept = parsed.concept_question and concept_allowed and not data
    if is_concept:
        logger.info("Concept question: replying with its location only")
    elif parsed.concept_question:
        logger.info("Concept flag ignored: route is not a topic-only route")
    text = concept_location_text(cited_ids, chunks) if is_concept else parsed.answer
    warnings = scan_warnings(cited_ids, chunks, settings) + data_caveats(data)
    return AnswerResult(
        text="\n\n".join([text, *replies_without_facts(data)]),
        cited_chunk_ids=cited_ids,
        warnings=warnings,
        answered=True,
    )
