import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.config import Settings, load_settings
from src.data.db import Database
from src.errors import DatabaseError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TABLES = {
    "departments",
    "classes",
    "students",
    "users",
    "courses",
    "enrollments",
    "exams",
    "marks",
    "grades",
    "documents",
}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(update={"sqlite": tmp_path / "nested" / "test.db"})
    return base.model_copy(update={"paths": paths})


@pytest.fixture
def database(settings: Settings) -> Iterator[Database]:
    with Database(settings) as opened:
        opened.create_schema()
        yield opened


def seed_student_and_exams(database: Database) -> None:
    connection = database.connection
    connection.execute("INSERT INTO departments (dept_id, name) VALUES (?, ?)", (1, "CSE"))
    connection.execute(
        "INSERT INTO classes (class_id, dept_id, name) VALUES (?, ?, ?)", (1, 1, "A")
    )
    connection.execute(
        "INSERT INTO students (student_id, name, class_id, dept_id, batch) VALUES (?, ?, ?, ?, ?)",
        ("S001", "Test Student", 1, 1, "2024"),
    )
    connection.execute("INSERT INTO courses (code, name) VALUES (?, ?)", ("BCSE303L", "OS"))
    for exam_id, exam_name in [(1, "CAT1"), (2, "CAT2")]:
        connection.execute(
            "INSERT INTO exams (exam_id, course_code, semester, name, max_marks, status) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (exam_id, "BCSE303L", "S5", exam_name, 50, "held"),
        )


def table_names(database: Database) -> set[str]:
    rows = database.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {row["name"] for row in rows}


def test_schema_creates_all_tables(database: Database, settings: Settings) -> None:
    assert table_names(database) >= EXPECTED_TABLES
    assert settings.paths.sqlite.is_file()


def test_schema_runs_twice_without_error(database: Database) -> None:
    database.create_schema()
    assert table_names(database) >= EXPECTED_TABLES


def test_null_and_zero_marks_stay_different(database: Database) -> None:
    seed_student_and_exams(database)
    insert_mark = "INSERT INTO marks (student_id, exam_id, attempt, score) VALUES (?, ?, ?, ?)"
    database.connection.execute(insert_mark, ("S001", 1, 1, None))
    database.connection.execute(insert_mark, ("S001", 2, 1, 0))
    rows = database.connection.execute(
        "SELECT exam_id, score FROM marks WHERE student_id = ? ORDER BY exam_id", ("S001",)
    ).fetchall()
    assert rows[0]["score"] is None
    assert rows[1]["score"] == 0
    assert rows[1]["score"] is not None
    null_count = database.connection.execute(
        "SELECT COUNT(*) FROM marks WHERE score IS NULL"
    ).fetchone()[0]
    assert null_count == 1


@pytest.mark.parametrize(
    ("sql", "params"),
    [
        ("INSERT INTO marks (student_id, exam_id, score) VALUES (?, ?, ?)", ("S001", 1, -1)),
        ("INSERT INTO marks (student_id, exam_id, score) VALUES (?, ?, ?)", ("S999", 1, 5)),
        (
            "INSERT INTO exams (course_code, semester, name, max_marks, status) "
            "VALUES (?, ?, ?, ?, ?)",
            ("BCSE303L", "S5", "FAT", 100, "unknown"),
        ),
        ("INSERT INTO users (user_id, role, password_hash) VALUES (?, ?, ?)", ("u1", "hod", "x")),
        (
            "INSERT INTO users (user_id, role, password_hash) VALUES (?, ?, ?)",
            ("u2", "student", "x"),
        ),
    ],
)
def test_invalid_rows_are_rejected(
    database: Database, sql: str, params: tuple[object, ...]
) -> None:
    seed_student_and_exams(database)
    with pytest.raises(sqlite3.IntegrityError):
        database.connection.execute(sql, params)


def test_old_rules_table_is_dropped(database: Database) -> None:
    assert "rules" not in table_names(database)
    database.connection.execute("CREATE TABLE rules (rule_id INTEGER PRIMARY KEY)")
    database.create_schema()
    assert "rules" not in table_names(database)


def count_departments(settings: Settings) -> int:
    with Database(settings) as reopened:
        return reopened.connection.execute("SELECT COUNT(*) FROM departments").fetchone()[0]


def test_clean_exit_commits_writes(settings: Settings) -> None:
    with Database(settings) as database:
        database.create_schema()
        database.connection.execute("INSERT INTO departments (name) VALUES (?)", ("CSE",))
    assert count_departments(settings) == 1


def test_error_exit_rolls_back_writes(settings: Settings) -> None:
    with Database(settings) as database:
        database.create_schema()
    with pytest.raises(RuntimeError), Database(settings) as database:
        database.connection.execute("INSERT INTO departments (name) VALUES (?)", ("CSE",))
        raise RuntimeError("abort")
    assert count_departments(settings) == 0


def test_unopenable_path_raises_database_error(settings: Settings, tmp_path: Path) -> None:
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("x", encoding="utf-8")
    paths = settings.paths.model_copy(update={"sqlite": blocking_file / "test.db"})
    with pytest.raises(DatabaseError):
        Database(settings.model_copy(update={"paths": paths}))
