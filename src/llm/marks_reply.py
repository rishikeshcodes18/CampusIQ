import logging

from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.data.tools import ExamStatus
from src.llm.answer import AnswerResult, DataResult, data_replies
from src.llm.data_text import format_number, marks_facts_text, score_text
from src.llm.prompts import RELATIVE_GRADE
from src.llm.reply_type import (
    Comparison,
    Direction,
    asks_difference,
    asks_lowest,
    find_comparison,
)
from src.llm.router import Route

logger = logging.getLogger(__name__)

NO_COURSES = "You are not registered for any course."
NO_EXAM_HELD = "No exam has been held yet."
DIRECTION_TEXT: dict[Direction, str] = {
    "above": "above",
    "below": "below",
    "at_least": "at least",
    "at_most": "at most",
}


class MarkEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    course_code: str
    exam_name: str
    max_marks: float
    status: ExamStatus
    score: float | None

    @property
    def is_held(self) -> bool:
        return self.score is not None and self.status != "cancelled"

    @property
    def line(self) -> str:
        return score_text(self.status, self.score, self.max_marks)


def mark_entries(data: list[DataResult]) -> list[MarkEntry]:
    return [
        MarkEntry(course_code=result.course_code, **row)
        for result in data
        for row in result.facts.get("marks", [])
    ]


def compact(text: str) -> str:
    return "".join(text.lower().split())


def exam_entries(entries: list[MarkEntry], exam_name: str | None) -> list[MarkEntry]:
    if exam_name is None:
        return entries
    return [entry for entry in entries if compact(entry.exam_name) == compact(exam_name)]


def held_total_text(entries: list[MarkEntry]) -> str:
    held = [entry for entry in entries if entry.is_held]
    if not held:
        return NO_EXAM_HELD
    scored = round(sum(entry.score or 0 for entry in held), 2)
    maximum = round(sum(entry.max_marks for entry in held), 2)
    return f"Held total: {format_number(scored)} / {format_number(maximum)}."


def course_row(code: str, names: dict[str, str], entries: list[MarkEntry]) -> str:
    exams = "; ".join(f"{entry.exam_name} {entry.line}" for entry in entries)
    return f"{code} ({names.get(code, code)}): {exams}. {held_total_text(entries)}"


def held_sum(entries: list[MarkEntry]) -> float:
    return round(sum(entry.score or 0 for entry in entries if entry.is_held), 2)


def difference_line(by_course: dict[str, list[MarkEntry]]) -> str:
    (first, first_entries), (second, second_entries) = list(by_course.items())[:2]
    first_sum, second_sum = held_sum(first_entries), held_sum(second_entries)
    return (
        f"Difference in held totals: {first} {format_number(first_sum)} - {second} "
        f"{format_number(second_sum)} = {format_number(round(first_sum - second_sum, 2))}."
    )


def table_reply(
    entries: list[MarkEntry], names: dict[str, str], question: str, settings: Settings
) -> str:
    by_course: dict[str, list[MarkEntry]] = {}
    for entry in entries:
        by_course.setdefault(entry.course_code, []).append(entry)
    lines = ["Marks by course:", *(course_row(c, names, e) for c, e in by_course.items())]
    if len(by_course) == 2 and asks_difference(question, settings):
        lines.append(difference_line(by_course))
    elif len(by_course) > 1:
        lines.append(
            f"All held exams together: {held_total_text(entries).removeprefix('Held total: ')}"
        )
    return "\n".join(lines)


def percent_of_max(entry: MarkEntry) -> float:
    return (entry.score or 0) / entry.max_marks * 100 if entry.max_marks else 0.0


def extreme_reply(entries: list[MarkEntry], question: str, settings: Settings) -> str:
    held = [entry for entry in entries if entry.is_held]
    if not held:
        return NO_EXAM_HELD
    lowest = asks_lowest(question, settings)
    values = [round(percent_of_max(entry), 6) for entry in held]
    target = min(values) if lowest else max(values)
    winners = "; ".join(
        f"{entry.exam_name} in {entry.course_code}, {entry.line}"
        for entry, value in zip(held, values, strict=True)
        if value == target
    )
    text = f"{'Lowest' if lowest else 'Highest'} score: {winners}."
    if len({entry.max_marks for entry in held}) > 1:
        text += " Ranked by percentage of each exam's total marks."
    left_out = len(entries) - len(held)
    return (
        f"{text} {left_out} exam(s) not held yet or cancelled are left out." if left_out else text
    )


def passes(entry: MarkEntry, comparison: Comparison) -> bool:
    value = percent_of_max(entry) if comparison.percent else entry.score or 0
    checks = {
        "above": value > comparison.threshold,
        "below": value < comparison.threshold,
        "at_least": value >= comparison.threshold,
        "at_most": value <= comparison.threshold,
    }
    return checks[comparison.direction]


def yes_no_line(entry: MarkEntry, comparison: Comparison) -> str:
    if not entry.is_held:
        return f"{entry.exam_name} in {entry.course_code}: {entry.line}, nothing to compare."
    answer = "Yes" if passes(entry, comparison) else "No"
    unit = "%" if comparison.percent else ""
    limit = f"{DIRECTION_TEXT[comparison.direction]} {format_number(comparison.threshold)}{unit}"
    return f"{answer}. {entry.exam_name} in {entry.course_code} is {entry.line}; asked: {limit}."


def yes_no_reply(entries: list[MarkEntry], comparison: Comparison) -> str:
    return "\n".join(yes_no_line(entry, comparison) for entry in entries)


def marks_data_ok(route: Route, data: list[DataResult]) -> bool:
    return (
        route.intents == ["marks"]
        and bool(data)
        and all(result.tool == "marks" and not result.blocked for result in data)
    )


def python_marks_reply(
    route: Route,
    data: list[DataResult],
    names: dict[str, str],
    question: str,
    settings: Settings,
    owner: str | None = None,
) -> AnswerResult | None:
    if not marks_data_ok(route, data) or route.reply_type == "grade":
        return None
    one_course = len({result.course_code for result in data}) == 1
    if route.reply_type == "mark" and route.exam_name is not None and one_course:
        return None
    shown = [result for result in data if result.facts.get("marks")]
    entries = exam_entries(mark_entries(shown), route.exam_name)
    if not entries:
        return None
    comparison = find_comparison(question, settings)
    if route.reply_type == "yes_no" and comparison is not None:
        text = yes_no_reply(entries, comparison)
    elif route.reply_type == "max":
        text = extreme_reply(entries, question, settings)
    elif len(shown) == 1:
        text = marks_facts_text(
            shown[0].course_code,
            [e.model_dump(exclude={"course_code"}) for e in entries],
            owner,
        )
    else:
        text = table_reply(entries, names, question, settings)
    return AnswerResult(text=text, cited_chunk_ids=[], warnings=[], answered=True)


def partial_marks_reply(
    route: Route,
    data: list[DataResult],
    names: dict[str, str],
    question: str,
    settings: Settings,
    owner: str | None,
) -> AnswerResult | None:
    usable = [result for result in data if not result.blocked]
    if len(data) < 2 or not usable or len(usable) == len(data):
        return None
    marks = python_marks_reply(route, usable, names, question, settings, owner)
    if marks is None:
        return None
    missing = data_replies([result for result in data if result.blocked])
    return marks.model_copy(update={"text": "\n".join([marks.text, *missing])})


def grade_row(result: DataResult) -> str:
    if result.facts.get("status") == "graded":
        points = result.facts.get("grade_points")
        extra = f" (grade points {format_number(points)})" if points is not None else ""
        return f"{result.course_code}: grade {result.facts['grade']}{extra}"
    if result.reply == RELATIVE_GRADE:
        return f"{result.course_code}: relative grading, so no grade is predicted"
    return f"{result.course_code}: no grade recorded yet"


def python_grades_reply(route: Route, data: list[DataResult]) -> AnswerResult | None:
    many = route.all_courses or len(route.course_codes) > 1
    if route.intents != ["grades"] or not many or not data:
        return None
    if any(result.tool != "grade_outlook" or result.blocked for result in data):
        return None
    text = "\n".join(["Grades by course:", *(grade_row(result) for result in data)])
    return AnswerResult(text=text, cited_chunk_ids=[], warnings=[], answered=True)
