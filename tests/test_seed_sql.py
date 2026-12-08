import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from src import cli
from src.config import Settings, load_settings
from src.data.db import Database
from src.data.seed_sql import SEED_TABLES, load_seed_sql
from src.data.tools import Caller, get_grades, get_marks
from src.errors import DatabaseError, SeedError
from src.llm.prompts import NOT_ENROLLED

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEED_DATA_PATH = PROJECT_ROOT / "data" / "student_seed.sql"
INSERT_ADMIN = "INSERT INTO users VALUES ('u_admin', NULL, 'admin', 'hash')"
LINE_TABLE = re.compile(r'^INSERT INTO "(\w+)"')


def make_settings(tmp_path: Path, db_name: str) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(update={"sqlite": tmp_path / db_name})
    return base.model_copy(update={"paths": paths})


def table_rows(settings: Settings) -> dict[str, list[tuple[object, ...]]]:
    with Database(settings) as database:
        return {
            table: [
                tuple(row)
                for row in database.connection.execute(f"SELECT * FROM {table} ORDER BY 1, 2")
            ]
            for table in SEED_TABLES
        }


@pytest.fixture
def target(tmp_path: Path) -> Settings:
    settings = make_settings(tmp_path, "target.db")
    with Database(settings) as database:
        database.create_schema()
        database.connection.execute(INSERT_ADMIN)
    return settings


def load(settings: Settings, sql_path: Path) -> None:
    with Database(settings) as database:
        load_seed_sql(database, settings, sql_path)


def scalar(settings: Settings, query: str) -> object:
    with Database(settings) as database:
        return database.connection.execute(query).fetchone()[0]


def test_file_holds_only_seed_table_inserts() -> None:
    lines = SEED_DATA_PATH.read_text(encoding="utf-8").splitlines()
    tables = {LINE_TABLE.match(line).group(1) for line in lines if LINE_TABLE.match(line)}
    assert lines and all(LINE_TABLE.match(line) for line in lines)
    assert tables == set(SEED_TABLES)


def test_every_line_becomes_one_row(target: Settings) -> None:
    lines = SEED_DATA_PATH.read_text(encoding="utf-8").splitlines()
    lines_per_table = Counter(LINE_TABLE.match(line).group(1) for line in lines)
    load(target, SEED_DATA_PATH)
    rows = table_rows(target)
    assert {table: len(rows[table]) for table in SEED_TABLES} == dict(lines_per_table)


def test_reload_replaces_data_and_keeps_admin(target: Settings) -> None:
    load(target, SEED_DATA_PATH)
    first = table_rows(target)
    load(target, SEED_DATA_PATH)
    assert table_rows(target) == first
    assert scalar(target, "SELECT COUNT(*) FROM users WHERE role = 'admin'") == 1


@pytest.mark.parametrize(
    "bad_line",
    [
        "DROP TABLE users;",
        "DELETE FROM users;",
        "INSERT INTO \"users\" VALUES('x',NULL,'admin','h');",
    ],
)
def test_non_seed_lines_are_refused(target: Settings, tmp_path: Path, bad_line: str) -> None:
    sql_path = tmp_path / "bad.sql"
    sql_path.write_text(bad_line + "\n", encoding="utf-8")
    with pytest.raises(SeedError, match="line 1"):
        load(target, sql_path)
    assert scalar(target, "SELECT COUNT(*) FROM users") == 1


def test_second_statement_on_a_line_is_not_run(target: Settings, tmp_path: Path) -> None:
    load(target, SEED_DATA_PATH)
    before = table_rows(target)
    sql_path = tmp_path / "smuggled.sql"
    smuggled = "INSERT INTO \"departments\" VALUES(99,'X'); DROP TABLE users; --);"
    sql_path.write_text(smuggled + "\n", encoding="utf-8")
    with pytest.raises(DatabaseError):
        load(target, sql_path)
    assert table_rows(target) == before
    assert scalar(target, "SELECT COUNT(*) FROM users") == 1


def test_cli_loads_seed_sql(tmp_path: Path) -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"]["sqlite"] = str(tmp_path / "cli.db")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert cli.main(["--config", str(config_path), "seed", "--sql", str(SEED_DATA_PATH)]) == 0
    assert cli.main(["--config", str(config_path), "seed", "--sql", str(tmp_path / "no.sql")]) == 1
    with pytest.raises(SystemExit):
        cli.main(["--config", str(config_path), "seed"])


REPEAT_STUDENT = Caller(user_id="u_repeat", role="student", student_id="2023ECE0094")
NEW_STUDENT = Caller(user_id="u_new", role="student", student_id="2024CSE0201")
REAL_SEED_CHECKS = {
    "foreign key errors": "SELECT COUNT(*) FROM pragma_foreign_key_check",
    "mark over exam max": (
        "SELECT COUNT(*) FROM marks JOIN exams USING (exam_id) WHERE score > max_marks"
    ),
    "NULL mark on held exam": (
        "SELECT COUNT(*) FROM marks JOIN exams USING (exam_id) "
        "WHERE score IS NULL AND status = 'held'"
    ),
    "score on exam not held": (
        "SELECT COUNT(*) FROM marks JOIN exams USING (exam_id) "
        "WHERE score IS NOT NULL AND status != 'held'"
    ),
    "mark without enrollment": (
        "SELECT COUNT(*) FROM marks JOIN exams USING (exam_id) WHERE NOT EXISTS ("
        "SELECT 1 FROM enrollments e WHERE e.student_id = marks.student_id "
        "AND e.course_code = exams.course_code AND e.semester = exams.semester "
        "AND e.attempt = marks.attempt)"
    ),
    "enrollment missing a mark row": (
        "SELECT COUNT(*) FROM enrollments e JOIN exams x "
        "ON x.course_code = e.course_code AND x.semester = e.semester WHERE NOT EXISTS ("
        "SELECT 1 FROM marks m WHERE m.student_id = e.student_id AND m.exam_id = x.exam_id "
        "AND m.attempt = e.attempt)"
    ),
    "grade on course with exam not held": (
        "SELECT COUNT(*) FROM grades g WHERE EXISTS (SELECT 1 FROM exams x "
        "WHERE x.course_code = g.course_code AND x.semester = g.semester "
        "AND x.status = 'scheduled')"
    ),
    "completed course without grade": (
        "SELECT COUNT(*) FROM enrollments e WHERE NOT EXISTS (SELECT 1 FROM exams x "
        "WHERE x.course_code = e.course_code AND x.semester = e.semester "
        "AND x.status = 'scheduled') AND NOT EXISTS (SELECT 1 FROM grades g "
        "WHERE g.student_id = e.student_id AND g.course_code = e.course_code "
        "AND g.semester = e.semester AND g.attempt = e.attempt)"
    ),
}
REAL_SEED_EDGE_CASES = {
    "second attempt after an F": (
        "SELECT COUNT(*) FROM enrollments e JOIN grades g ON g.student_id = e.student_id "
        "AND g.course_code = e.course_code AND g.attempt = e.attempt - 1 "
        "WHERE e.attempt = 2 AND g.grade = 'F'"
    ),
    "cancelled exam": "SELECT COUNT(*) FROM exams WHERE status = 'cancelled'",
    "score of zero": "SELECT COUNT(*) FROM marks WHERE score = 0",
    "zero on a second attempt": "SELECT COUNT(*) FROM marks WHERE score = 0 AND attempt = 2",
    "student without enrollment": (
        "SELECT COUNT(*) FROM students s WHERE NOT EXISTS ("
        "SELECT 1 FROM enrollments e WHERE e.student_id = s.student_id)"
    ),
    "student in only some courses": (
        "SELECT COUNT(*) FROM (SELECT student_id FROM enrollments GROUP BY student_id "
        "HAVING COUNT(DISTINCT course_code) < (SELECT COUNT(*) FROM courses))"
    ),
}


@pytest.fixture
def real_seed(tmp_path: Path) -> Iterator[Database]:
    settings = make_settings(tmp_path, "real.db")
    with Database(settings) as database:
        database.create_schema()
        load_seed_sql(database, settings, SEED_DATA_PATH)
        yield database


@pytest.mark.parametrize("name", list(REAL_SEED_CHECKS))
def test_real_seed_file_is_consistent(real_seed: Database, name: str) -> None:
    assert real_seed.connection.execute(REAL_SEED_CHECKS[name]).fetchone()[0] == 0


@pytest.mark.parametrize("name", list(REAL_SEED_EDGE_CASES))
def test_real_seed_file_holds_edge_case(real_seed: Database, name: str) -> None:
    assert real_seed.connection.execute(REAL_SEED_EDGE_CASES[name]).fetchone()[0] > 0


def test_repeat_student_gets_latest_attempt_by_default(real_seed: Database) -> None:
    latest = get_marks(real_seed, REPEAT_STUDENT, "BCSE303L")
    assert latest.enrollment is not None
    assert (latest.enrollment.semester, latest.enrollment.attempt) == ("2026-WIN", 2)
    assert {row.exam_name: row.score for row in latest.marks}["FAT"] is None
    first = get_grades(real_seed, REPEAT_STUDENT, "BCSE303L", attempt=1)
    assert first.grade == "F"
    assert get_grades(real_seed, REPEAT_STUDENT, "BCSE303L").grade is None


def test_cancelled_exam_and_zero_stay_apart(real_seed: Database) -> None:
    caller = Caller(user_id="u_zero", role="student", student_id="2023CSE0001")
    rows = {row.exam_name: row for row in get_marks(real_seed, caller, "BCSE202L").marks}
    assert rows["CAT1"].score == 0 and rows["CAT1"].status == "held"
    assert rows["QUIZ"].score is None and rows["QUIZ"].status == "cancelled"
    assert rows["FAT"].score is None and rows["FAT"].status == "scheduled"


def test_student_not_enrolled_gets_fixed_reply(real_seed: Database) -> None:
    assert get_marks(real_seed, NEW_STUDENT, "BCSE202L").status == "ok"
    result = get_marks(real_seed, NEW_STUDENT, "BCSE303L")
    assert result.status == "not_enrolled"
    assert result.reply == NOT_ENROLLED.format(
        course_name="Operating Systems", course_code="BCSE303L"
    )
