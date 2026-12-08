import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.data.db import Database
from src.data.tools import Caller, ExamStatus, course_name, fetch
from src.llm.prompts import (
    CLASS_AMBIGUOUS,
    CLASS_NOT_FOUND,
    EXAM_NOT_FOUND,
    NO_CLASS_STUDENTS,
    NOT_YOUR_DATA,
)

logger = logging.getLogger(__name__)

ClassStatus = Literal[
    "ok", "not_your_data", "exam_not_found", "class_not_found", "class_ambiguous", "no_students"
]

SELECT_EXAM_BY_NAME = (
    "SELECT exam_id, course_code, name, semester, max_marks, status FROM exams "
    "WHERE course_code = ? AND UPPER(name) = ? ORDER BY exam_id DESC LIMIT 1"
)
SELECT_CLASS_BY_NAME = "SELECT class_id, name FROM classes WHERE UPPER(name) = ?"
SELECT_CLASS_MARKS = (
    "SELECT enrolled.student_id, marks.score, marks.exam_id IS NOT NULL AS has_mark_row "
    "FROM (SELECT enrollments.student_id, MAX(enrollments.attempt) AS attempt "
    "FROM enrollments JOIN students ON students.student_id = enrollments.student_id "
    "WHERE enrollments.course_code = ? AND enrollments.semester = ? "
    "AND (? IS NULL OR students.class_id = ?) GROUP BY enrollments.student_id) AS enrolled "
    "LEFT JOIN marks ON marks.student_id = enrolled.student_id AND marks.exam_id = ? "
    "AND marks.attempt = enrolled.attempt ORDER BY enrolled.student_id"
)


class ExamInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    exam_id: int
    course_code: str
    name: str
    semester: str
    max_marks: float
    status: ExamStatus


class StudentMark(BaseModel):
    model_config = ConfigDict(frozen=True)

    student_id: str
    score: float | None
    has_mark_row: bool


class ClassGroup(BaseModel):
    model_config = ConfigDict(frozen=True)

    class_id: int
    name: str


class ClassMarksResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: ClassStatus
    reply: str | None = None
    exam: ExamInfo | None = None
    class_name: str | None = None
    rows: list[StudentMark] = []


def class_access_reply(caller: Caller) -> str | None:
    if caller.role == "admin":
        return None
    logger.info("Student user %s asked for class marks", caller.user_id)
    return NOT_YOUR_DATA


def find_exam(database: Database, course_code: str, exam_name: str) -> ExamInfo | None:
    rows = fetch(database, SELECT_EXAM_BY_NAME, (course_code, exam_name.strip().upper()))
    return ExamInfo.model_validate(dict(rows[0])) if rows else None


def find_class(database: Database, class_name: str) -> ClassGroup | ClassMarksResult:
    rows = fetch(database, SELECT_CLASS_BY_NAME, (class_name.strip().upper(),))
    if len(rows) == 1:
        return ClassGroup.model_validate(dict(rows[0]))
    if rows:
        logger.info("Class name %s matches %d classes", class_name, len(rows))
        reply = CLASS_AMBIGUOUS.format(class_name=class_name.strip())
        return ClassMarksResult(status="class_ambiguous", reply=reply)
    reply = CLASS_NOT_FOUND.format(class_name=class_name.strip())
    return ClassMarksResult(status="class_not_found", reply=reply)


def enrolled_marks(
    database: Database, exam: ExamInfo, class_group: ClassGroup | None
) -> list[StudentMark]:
    class_id = class_group.class_id if class_group else None
    params = (exam.course_code, exam.semester, class_id, class_id, exam.exam_id)
    return [
        StudentMark.model_validate(dict(row)) for row in fetch(database, SELECT_CLASS_MARKS, params)
    ]


def exam_not_found(database: Database, course_code: str, exam_name: str) -> ClassMarksResult:
    reply = EXAM_NOT_FOUND.format(
        exam_name=exam_name.strip(),
        course_name=course_name(database, course_code),
        course_code=course_code,
    )
    return ClassMarksResult(status="exam_not_found", reply=reply)


def get_class_marks(
    database: Database,
    caller: Caller,
    course_code: str,
    exam_name: str,
    class_name: str | None = None,
) -> ClassMarksResult:
    refusal = class_access_reply(caller)
    if refusal is not None:
        return ClassMarksResult(status="not_your_data", reply=refusal)
    course_code = course_code.strip().upper()
    exam = find_exam(database, course_code, exam_name)
    if exam is None:
        return exam_not_found(database, course_code, exam_name)
    class_group = find_class(database, class_name) if class_name else None
    if isinstance(class_group, ClassMarksResult):
        return class_group
    rows = enrolled_marks(database, exam, class_group)
    if not rows:
        name = course_name(database, course_code)
        reply = NO_CLASS_STUDENTS.format(course_name=name, course_code=course_code)
        return ClassMarksResult(status="no_students", reply=reply)
    logger.info("Admin %s read %d rows for exam %d", caller.user_id, len(rows), exam.exam_id)
    group_name = class_group.name if class_group else None
    return ClassMarksResult(status="ok", exam=exam, class_name=group_name, rows=rows)
