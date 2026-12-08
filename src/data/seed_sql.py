import json
import logging
import re
import sqlite3
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.data.db import Database
from src.errors import DatabaseError, SeedError
from src.ingest.courses import Course, load_courses

logger = logging.getLogger(__name__)

CLEAR_STUDENT_DATA = (
    "DELETE FROM marks",
    "DELETE FROM grades",
    "DELETE FROM enrollments",
    "DELETE FROM exams",
    "DELETE FROM users WHERE role = 'student'",
    "DELETE FROM students",
    "DELETE FROM classes",
    "DELETE FROM departments",
)
UPSERT_COURSE = (
    "INSERT INTO courses (code, name, aliases, credits, grading_type, course_type) "
    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(code) DO UPDATE SET name = excluded.name, "
    "aliases = excluded.aliases, credits = excluded.credits, "
    "grading_type = excluded.grading_type, course_type = excluded.course_type"
)

SEED_TABLES = ("departments", "classes", "students", "enrollments", "exams", "marks", "grades")
INSERT_LINE = re.compile(r'^INSERT INTO "(\w+)" VALUES\(.*\);$')
COUNT_ROWS = {
    "students": "SELECT COUNT(*) FROM students",
    "exams": "SELECT COUNT(*) FROM exams",
    "marks": "SELECT COUNT(*) FROM marks",
    "grades": "SELECT COUNT(*) FROM grades",
}


def insert_table(line: str) -> str | None:
    match = INSERT_LINE.match(line)
    return match.group(1) if match else None


class SeedReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    students: int
    exams: int
    marks: int
    grades: int


def insert_courses(connection: sqlite3.Connection, courses: list[Course]) -> None:
    connection.executemany(
        UPSERT_COURSE,
        [
            (c.code, c.name, json.dumps(c.aliases), c.credits, c.grading_type, c.course_type)
            for c in courses
        ],
    )


def seed_lines(sql_text: str, sql_path: Path) -> list[str]:
    lines: list[str] = []
    for line_no, raw_line in enumerate(sql_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if insert_table(line) not in SEED_TABLES:
            raise SeedError(
                f"{sql_path} line {line_no}: only one-line INSERT INTO a seed table is allowed "
                f"({', '.join(SEED_TABLES)})"
            )
        lines.append(line)
    return lines


def count_seed_rows(database: Database) -> SeedReport:
    counts = {
        name: database.connection.execute(query).fetchone()[0] for name, query in COUNT_ROWS.items()
    }
    return SeedReport(**counts)


def load_seed_sql(database: Database, settings: Settings, sql_path: Path) -> SeedReport:
    try:
        sql_text = sql_path.read_text(encoding="utf-8")
    except OSError as error:
        raise SeedError(f"Cannot read {sql_path}: {error}") from error
    lines = seed_lines(sql_text, sql_path)
    courses = load_courses(settings.paths.courses)
    connection = database.connection
    try:
        for statement in CLEAR_STUDENT_DATA:
            connection.execute(statement)
        insert_courses(connection, courses)
        for line in lines:
            connection.execute(line)
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot load {sql_path}: {error}") from error
    report = count_seed_rows(database)
    logger.info("Loaded %s from %s", report, sql_path)
    return report
