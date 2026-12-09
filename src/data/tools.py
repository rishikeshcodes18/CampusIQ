import logging
import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.data.db import Database
from src.errors import AccessDeniedError, DatabaseError
from src.llm.prompts import (
    ASK_WHICH_STUDENT,
    NOT_ENROLLED,
    NOT_ENROLLED_ADMIN,
    NOT_YOUR_DATA,
    STUDENT_NOT_FOUND,
)
from src.rules.store import RuleRow, active_rules, list_rules

logger = logging.getLogger(__name__)

ToolStatus = Literal[
    "ok", "not_enrolled", "not_your_data", "student_not_found", "ask_which_student"
]
ExamStatus = Literal["scheduled", "held", "cancelled"]

SELECT_STUDENT_EXISTS = "SELECT 1 FROM students WHERE student_id = ?"
SELECT_STUDENT_BY_NAME = (
    "SELECT student_id FROM students WHERE lower(name) = ?1 "
    "OR substr(lower(name), 1, length(?1) + 1) = ?1 || ' '"
)
SELECT_ENROLLED_COURSES = (
    "SELECT DISTINCT course_code FROM enrollments WHERE student_id = ? ORDER BY course_code"
)
SELECT_COURSE_NAME = "SELECT name FROM courses WHERE code = ?"
SELECT_GRADING_TYPE = "SELECT grading_type FROM courses WHERE code = ?"
SELECT_LATEST_ENROLLMENT = (
    "SELECT semester, attempt FROM enrollments WHERE student_id = ? AND course_code = ? "
    "ORDER BY attempt DESC, rowid DESC LIMIT 1"
)
SELECT_ENROLLMENT_ATTEMPT = (
    "SELECT semester, attempt FROM enrollments WHERE student_id = ? AND course_code = ? "
    "AND attempt = ? ORDER BY rowid DESC LIMIT 1"
)
SELECT_MARKS = (
    "SELECT exams.exam_id, exams.name AS exam_name, exams.max_marks, exams.status, "
    "marks.score, marks.exam_id IS NOT NULL AS has_mark_row "
    "FROM exams LEFT JOIN marks ON marks.exam_id = exams.exam_id "
    "AND marks.student_id = ? AND marks.attempt = ? "
    "WHERE exams.course_code = ? AND exams.semester = ? ORDER BY exams.exam_id"
)
SELECT_GRADE = (
    "SELECT grade, grade_points FROM grades WHERE student_id = ? AND course_code = ? "
    "AND semester = ? AND attempt = ?"
)


class Caller(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    role: Literal["student", "admin"]
    student_id: str | None


class DataTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    student_id: str | None = None
    other_student: bool = False
    word_mention: bool = False


class TargetResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: ToolStatus
    student_id: str | None = None
    reply: str | None = None


class Enrollment(BaseModel):
    model_config = ConfigDict(frozen=True)

    course_code: str
    course_name: str
    semester: str
    attempt: int


class MarkRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    exam_id: int
    exam_name: str
    max_marks: float
    status: ExamStatus
    score: float | None
    has_mark_row: bool


class MarksResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: ToolStatus
    reply: str | None = None
    enrollment: Enrollment | None = None
    marks: list[MarkRow] = []


class GradeResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: ToolStatus
    reply: str | None = None
    enrollment: Enrollment | None = None
    grade: str | None = None
    grade_points: float | None = None


def normalize_student_id(student_id: str | None) -> str | None:
    if student_id is None or not student_id.strip():
        return None
    return student_id.strip().upper()


def fetch(database: Database, query: str, params: tuple[object, ...]) -> list[sqlite3.Row]:
    try:
        return database.connection.execute(query, params).fetchall()
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot read student data: {error}") from error


def mentioned_name(mention: str | None) -> str | None:
    named = normalize_student_id(mention)
    if named is None:
        return None
    name = named.removesuffix("'S").removesuffix("’S").strip()
    return name or None


def matching_students(database: Database, mention: str | None) -> list[str]:
    name = mentioned_name(mention)
    if name is None:
        return []
    if fetch(database, SELECT_STUDENT_EXISTS, (name,)):
        return [name]
    rows = fetch(database, SELECT_STUDENT_BY_NAME, (name.lower(),))
    return [str(normalize_student_id(row["student_id"])) for row in rows]


def resolve_student(database: Database, mention: str | None) -> str | None:
    matches = matching_students(database, mention)
    return matches[0] if len(matches) == 1 else None


def student_target(database: Database, caller: Caller, target: DataTarget) -> TargetResult:
    if caller.student_id is None:
        raise AccessDeniedError(f"User {caller.user_id} has no student record")
    own_id = normalize_student_id(caller.student_id)
    matches = matching_students(database, target.student_id)
    if matches == [own_id]:
        return TargetResult(status="ok", student_id=caller.student_id)
    named = normalize_student_id(target.student_id) is not None
    word_only = named and not matches and target.word_mention
    if (named and not word_only) or target.other_student:
        logger.info("Student user %s asked for another student's data", caller.user_id)
        return TargetResult(status="not_your_data", reply=NOT_YOUR_DATA)
    return TargetResult(status="ok", student_id=caller.student_id)


def admin_target(database: Database, caller: Caller, target: DataTarget) -> TargetResult:
    matches = matching_students(database, target.student_id)
    if len(matches) == 1:
        return TargetResult(status="ok", student_id=matches[0])
    unnamed = normalize_student_id(target.student_id) is None or (
        not matches and target.word_mention
    )
    if len(matches) > 1 or unnamed:
        return TargetResult(status="ask_which_student", reply=ASK_WHICH_STUDENT)
    shown = mentioned_name(target.student_id) or str(normalize_student_id(target.student_id))
    logger.info("Admin %s named unknown student %s", caller.user_id, shown)
    return TargetResult(
        status="student_not_found", reply=STUDENT_NOT_FOUND.format(student_id=shown)
    )


def target_student(database: Database, caller: Caller, target: DataTarget) -> TargetResult:
    if caller.role == "admin":
        return admin_target(database, caller, target)
    return student_target(database, caller, target)


def course_name(database: Database, course_code: str) -> str:
    rows = fetch(database, SELECT_COURSE_NAME, (course_code,))
    return rows[0]["name"] if rows else course_code


def course_grading_type(database: Database, course_code: str) -> str | None:
    rows = fetch(database, SELECT_GRADING_TYPE, (course_code.strip().upper(),))
    return rows[0]["grading_type"] if rows else None


def find_enrollment(
    database: Database, student_id: str, course_code: str, attempt: int | None
) -> Enrollment | None:
    if attempt is None:
        rows = fetch(database, SELECT_LATEST_ENROLLMENT, (student_id, course_code))
    else:
        rows = fetch(database, SELECT_ENROLLMENT_ATTEMPT, (student_id, course_code, attempt))
    if not rows:
        return None
    return Enrollment(
        course_code=course_code,
        course_name=course_name(database, course_code),
        semester=rows[0]["semester"],
        attempt=rows[0]["attempt"],
    )


def not_enrolled_reply(
    database: Database, caller: Caller, student_id: str, course_code: str
) -> str:
    name = course_name(database, course_code)
    if caller.role == "admin":
        return NOT_ENROLLED_ADMIN.format(
            student_id=student_id, course_name=name, course_code=course_code
        )
    return NOT_ENROLLED.format(course_name=name, course_code=course_code)


def get_marks(
    database: Database,
    caller: Caller,
    course_code: str,
    target: DataTarget | None = None,
    attempt: int | None = None,
) -> MarksResult:
    resolved = target_student(database, caller, target or DataTarget())
    if resolved.student_id is None:
        return MarksResult(status=resolved.status, reply=resolved.reply)
    student_id = resolved.student_id
    course_code = course_code.strip().upper()
    enrollment = find_enrollment(database, student_id, course_code, attempt)
    if enrollment is None:
        logger.debug("Student %s not enrolled in %s", student_id, course_code)
        return MarksResult(
            status="not_enrolled",
            reply=not_enrolled_reply(database, caller, student_id, course_code),
        )
    params = (student_id, enrollment.attempt, course_code, enrollment.semester)
    rows = fetch(database, SELECT_MARKS, params)
    marks = [MarkRow.model_validate(dict(row)) for row in rows]
    return MarksResult(status="ok", enrollment=enrollment, marks=marks)


def get_grades(
    database: Database,
    caller: Caller,
    course_code: str,
    target: DataTarget | None = None,
    attempt: int | None = None,
) -> GradeResult:
    resolved = target_student(database, caller, target or DataTarget())
    if resolved.student_id is None:
        return GradeResult(status=resolved.status, reply=resolved.reply)
    student_id = resolved.student_id
    course_code = course_code.strip().upper()
    enrollment = find_enrollment(database, student_id, course_code, attempt)
    if enrollment is None:
        logger.debug("Student %s not enrolled in %s", student_id, course_code)
        return GradeResult(
            status="not_enrolled",
            reply=not_enrolled_reply(database, caller, student_id, course_code),
        )
    params = (student_id, course_code, enrollment.semester, enrollment.attempt)
    rows = fetch(database, SELECT_GRADE, params)
    if not rows:
        return GradeResult(status="ok", enrollment=enrollment)
    return GradeResult(
        status="ok",
        enrollment=enrollment,
        grade=rows[0]["grade"],
        grade_points=rows[0]["grade_points"],
    )


class EnrolledResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: ToolStatus
    reply: str | None = None
    course_codes: list[str] = []


def get_enrolled_courses(
    database: Database, caller: Caller, target: DataTarget | None = None
) -> EnrolledResult:
    resolved = target_student(database, caller, target or DataTarget())
    if resolved.student_id is None:
        return EnrolledResult(status=resolved.status, reply=resolved.reply)
    rows = fetch(database, SELECT_ENROLLED_COURSES, (resolved.student_id,))
    return EnrolledResult(status="ok", course_codes=[row["course_code"] for row in rows])


def get_rules(database: Database, course_code: str) -> list[RuleRow]:
    code = course_code.strip().upper()
    rows = [row for row in list_rules(database) if row.course_code in (None, code)]
    return active_rules(rows)
