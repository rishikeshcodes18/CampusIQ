from typing import Any

from src.data.class_tools import ExamInfo, StudentMark
from src.data.tools import ExamStatus, MarkRow


def format_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else str(value)


def score_text(status: ExamStatus, score: float | None, max_marks: float) -> str:
    if status == "cancelled":
        return "cancelled"
    if score is None:
        return "not held yet"
    if score == 0:
        return f"0 / {format_number(max_marks)} (scored zero)"
    return f"{format_number(score)} / {format_number(max_marks)}"


def mark_line(mark: MarkRow) -> str:
    return f"{mark.exam_name}: {score_text(mark.status, mark.score, mark.max_marks)}"


def marks_text(marks: list[MarkRow]) -> str:
    return "\n".join(mark_line(mark) for mark in marks)


def marks_facts_text(
    course_code: str, rows: list[dict[str, Any]], student_id: str | None = None
) -> str:
    lines = [
        f"- {row['exam_name']}: {score_text(row['status'], row['score'], row['max_marks'])}"
        for row in rows
    ]
    owner = f" of {student_id}" if student_id else ""
    return "\n".join([f"Marks{owner} in {course_code}:", *lines])


def class_marks_text(exam: ExamInfo, rows: list[StudentMark], class_name: str | None) -> str:
    group = f"class {class_name}" if class_name else "all classes"
    header = (
        f"{exam.course_code} {exam.name}, semester {exam.semester}, {group}, "
        f"{len(rows)} enrolled students:"
    )
    lines = [
        f"{row.student_id}: {score_text(exam.status, row.score, exam.max_marks)}" for row in rows
    ]
    return "\n".join([header, *lines])
