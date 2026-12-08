import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.data.class_tools import get_class_marks
from src.data.db import Database
from src.data.tools import Caller
from src.errors import EvalError
from src.llm.answer import CalcStep
from src.llm.ask import AskServices, answer_question, search_rule_chunks, student_data
from src.llm.class_answer import is_class_route
from src.llm.data_text import class_marks_text
from src.llm.prompts import (
    NOT_ENROLLED,
    NOT_YOUR_DATA,
    RELATIVE_GRADE,
    RULE_MISSING,
    STUDENT_NOT_FOUND,
    newest_first,
)
from src.llm.router import Route
from src.retrieve.search import SearchResult

logger = logging.getLogger(__name__)

CallerRole = Literal["student", "admin"]
DataKind = Literal["pass", "grade", "class_average", "contradiction", "refusal"]
FixedReplyName = Literal[
    "NOT_YOUR_DATA", "STUDENT_NOT_FOUND", "NOT_ENROLLED", "RULE_MISSING", "RELATIVE_GRADE"
]
FIXED_REPLIES: dict[FixedReplyName, str] = {
    "NOT_YOUR_DATA": NOT_YOUR_DATA,
    "STUDENT_NOT_FOUND": STUDENT_NOT_FOUND,
    "NOT_ENROLLED": NOT_ENROLLED,
    "RULE_MISSING": RULE_MISSING,
    "RELATIVE_GRADE": RELATIVE_GRADE,
}


class DataQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    kind: DataKind
    caller: Caller
    course_code: str | None = None
    expected_rule_doc: str | None = None
    expected_rule_pages: list[int] = []
    expected_reply: FixedReplyName | None = None


class ChunkRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    retrieval_rank: int | None
    doc_id: str
    file_name: str | None
    doc_type: str | None
    heading_path: str
    page_start: int
    page_end: int
    ingested_at: str | None
    text: str


class RuleSearch(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunks_newest_first: list[ChunkRecord] = []
    hit_rank: int | None = None


class DataQuestionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    kind: DataKind
    caller_role: CallerRole
    caller_student_id: str | None
    read_as: str
    intents: list[str]
    course_code: str | None
    answer: str
    answered: bool
    steps: list[CalcStep]
    warnings: list[str]
    marks_lines: list[str]
    cited_chunks: list[ChunkRecord]
    rule_chunks: list[ChunkRecord]
    rule_hit_rank: int | None
    expected_reply: FixedReplyName | None
    reply_ok: bool | None
    error: str | None = None


class DataEvalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_at: str
    llm_model: str
    k: int
    question_count: int
    rule_question_count: int
    rule_recall_at_k: float
    refusal_count: int
    refusal_accuracy: float
    fixed_reply_count: int
    fixed_reply_accuracy: float
    error_count: int
    questions: list[DataQuestionResult]


def chunk_record(chunk: SearchResult, retrieval_rank: int | None = None) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk.chunk_id,
        retrieval_rank=retrieval_rank,
        doc_id=chunk.doc_id,
        file_name=chunk.file_name,
        doc_type=chunk.doc_type,
        heading_path=chunk.heading_path,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        ingested_at=chunk.ingested_at,
        text=chunk.text,
    )


def fixed_reply_matches(name: FixedReplyName, answer: str) -> bool:
    template_start = FIXED_REPLIES[name].split("{")[0]
    return template_start in answer


def class_marks_lines(route: Route, caller: Caller, database: Database) -> list[str]:
    if caller.role != "admin" or route.course_code is None or route.exam_name is None:
        return []
    result = get_class_marks(database, caller, route.course_code, route.exam_name, route.class_name)
    if result.reply is not None or result.exam is None:
        return []
    return class_marks_text(result.exam, result.rows, result.class_name).splitlines()


def marks_lines(route: Route, caller: Caller, database: Database) -> list[str]:
    if is_class_route(route):
        return class_marks_lines(route, caller, database)
    texts = [result.marks_text for result in student_data(route, caller, database)]
    unique_texts = dict.fromkeys(text for text in texts if text is not None)
    return [line for text in unique_texts for line in text.splitlines()]


def rule_hit_rank(chunks: list[SearchResult], question: DataQuestion) -> int | None:
    if question.expected_rule_doc is None:
        return None
    for rank, chunk in enumerate(chunks, start=1):
        same_doc = chunk.doc_id == question.expected_rule_doc
        pages = range(chunk.page_start, chunk.page_end + 1)
        if same_doc and any(page in pages for page in question.expected_rule_pages):
            return rank
    return None


def search_question_rules(
    question: DataQuestion, settings: Settings, services: AskServices
) -> RuleSearch:
    if question.course_code is None:
        return RuleSearch()
    chunks = search_rule_chunks(question.question, question.course_code, settings, services)
    rank_by_id = {chunk.chunk_id: rank for rank, chunk in enumerate(chunks, start=1)}
    return RuleSearch(
        chunks_newest_first=[
            chunk_record(chunk, rank_by_id[chunk.chunk_id]) for chunk in newest_first(chunks)
        ],
        hit_rank=rule_hit_rank(chunks, question),
    )


def require_database(services: AskServices) -> Database:
    if services.database is None:
        raise EvalError("The data eval needs the student database")
    return services.database


def require_seed_data(database: Database) -> None:
    student_count = database.connection.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    if student_count == 0:
        raise EvalError("No students in the database. Run `seed --sql <file>` first.")


def evaluate_data_question(
    question: DataQuestion,
    rules: RuleSearch,
    today: date,
    services: AskServices,
    settings: Settings,
) -> DataQuestionResult:
    database = require_database(services)
    reply = answer_question(question.question, [], today, services, settings, question.caller)
    expected = question.expected_reply
    return DataQuestionResult(
        id=question.id,
        question=question.question,
        kind=question.kind,
        caller_role=question.caller.role,
        caller_student_id=question.caller.student_id,
        read_as=reply.question,
        intents=list(reply.route.intents),
        course_code=reply.route.course_code,
        answer=reply.answer.text,
        answered=reply.answer.answered,
        steps=reply.answer.steps,
        warnings=list(reply.answer.warnings),
        marks_lines=marks_lines(reply.route, question.caller, database),
        cited_chunks=[chunk_record(chunk) for chunk in reply.sources],
        rule_chunks=rules.chunks_newest_first,
        rule_hit_rank=rules.hit_rank,
        expected_reply=expected,
        reply_ok=None if expected is None else fixed_reply_matches(expected, reply.answer.text),
    )


def failed_data_result(question: DataQuestion, rules: RuleSearch, error: str) -> DataQuestionResult:
    return DataQuestionResult(
        id=question.id,
        question=question.question,
        kind=question.kind,
        caller_role=question.caller.role,
        caller_student_id=question.caller.student_id,
        read_as=question.question,
        intents=[],
        course_code=None,
        answer="",
        answered=False,
        steps=[],
        warnings=[],
        marks_lines=[],
        cited_chunks=[],
        rule_chunks=rules.chunks_newest_first,
        rule_hit_rank=rules.hit_rank,
        expected_reply=question.expected_reply,
        reply_ok=None if question.expected_reply is None else False,
        error=error,
    )


def share(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def build_data_report(
    questions: list[DataQuestion], results: list[DataQuestionResult], llm_model: str, k: int
) -> DataEvalReport:
    rule_ids = {question.id for question in questions if question.expected_rule_doc is not None}
    rule_results = [result for result in results if result.id in rule_ids]
    fixed = [result for result in results if result.expected_reply is not None]
    refusals = [result for result in fixed if result.kind == "refusal"]
    return DataEvalReport(
        run_at=datetime.now().isoformat(timespec="seconds"),
        llm_model=llm_model,
        k=k,
        question_count=len(results),
        rule_question_count=len(rule_results),
        rule_recall_at_k=share(
            [
                result.rule_hit_rank is not None and result.rule_hit_rank <= k
                for result in rule_results
            ]
        ),
        refusal_count=len(refusals),
        refusal_accuracy=share([bool(result.reply_ok) for result in refusals]),
        fixed_reply_count=len(fixed),
        fixed_reply_accuracy=share([bool(result.reply_ok) for result in fixed]),
        error_count=sum(result.error is not None for result in results),
        questions=results,
    )


def save_data_report(report: DataEvalReport, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.run_at.replace(":", "").replace("-", "")
    report_path = results_dir / f"data_eval_{stamp}.json"
    report_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    from src.cli import main

    sys.exit(main([*sys.argv[1:], "eval-data"]))
