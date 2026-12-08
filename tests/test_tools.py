from collections.abc import Iterator
from pathlib import Path

import pytest

from src.config import Settings, load_settings
from src.data.db import Database
from src.data.tools import Caller, get_grades, get_marks
from src.errors import AccessDeniedError
from src.llm.prompts import NOT_ENROLLED

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ALICE = Caller(user_id="u_alice", role="student", student_id="S001")
BOB = Caller(user_id="u_bob", role="student", student_id="S002")
CAROL = Caller(user_id="u_carol", role="student", student_id="S003")
STUDENT_WITHOUT_RECORD = Caller(user_id="u_ghost", role="student", student_id=None)

SEED_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S001', 'Alice Fake', 1, 1, '2023');
INSERT INTO students VALUES ('S002', 'Bob Fake', 1, 1, '2023');
INSERT INTO students VALUES ('S003', 'Carol Fake', 1, 1, '2023');
INSERT INTO courses (code, name) VALUES ('BCSE303L', 'Operating Systems');
INSERT INTO courses (code, name) VALUES ('BCSE302L', 'Database Systems');
INSERT INTO enrollments VALUES ('S001', 'BCSE303L', '2024-FALL', 1);
INSERT INTO enrollments VALUES ('S001', 'BCSE303L', '2025-WIN', 2);
INSERT INTO enrollments VALUES ('S002', 'BCSE303L', '2025-WIN', 1);
INSERT INTO enrollments VALUES ('S003', 'BCSE303L', '2025-WIN', 1);
INSERT INTO exams VALUES (1, 'BCSE303L', '2024-FALL', 'CAT1', 50, 'held');
INSERT INTO exams VALUES (2, 'BCSE303L', '2025-WIN', 'CAT1', 50, 'held');
INSERT INTO exams VALUES (3, 'BCSE303L', '2025-WIN', 'CAT2', 50, 'held');
INSERT INTO exams VALUES (4, 'BCSE303L', '2025-WIN', 'FAT', 100, 'scheduled');
INSERT INTO exams VALUES (5, 'BCSE303L', '2025-WIN', 'QUIZ', 10, 'cancelled');
INSERT INTO marks VALUES ('S001', 1, 1, 12);
INSERT INTO marks VALUES ('S001', 2, 2, 0);
INSERT INTO marks VALUES ('S001', 3, 2, 41);
INSERT INTO marks VALUES ('S001', 4, 2, NULL);
INSERT INTO marks VALUES ('S002', 2, 1, 47);
INSERT INTO marks VALUES ('S002', 3, 1, 49);
INSERT INTO marks VALUES ('S003', 2, 1, 5);
INSERT INTO marks VALUES ('S003', 3, 1, 6);
INSERT INTO grades VALUES ('S001', 'BCSE303L', '2024-FALL', 1, 'F', 0);
INSERT INTO grades VALUES ('S002', 'BCSE303L', '2025-WIN', 1, 'S', 10);
INSERT INTO grades VALUES ('S003', 'BCSE303L', '2025-WIN', 1, 'A', 9);
"""


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(update={"sqlite": tmp_path / "test.db"})
    settings: Settings = base.model_copy(update={"paths": paths})
    with Database(settings) as opened:
        opened.create_schema()
        opened.connection.executescript(SEED_SQL)
        yield opened


def scores(database: Database, caller: Caller, attempt: int | None = None) -> dict[str, object]:
    result = get_marks(database, caller, "BCSE303L", attempt=attempt)
    return {row.exam_name: row.score for row in result.marks}


def test_student_gets_only_own_marks(database: Database) -> None:
    assert scores(database, ALICE) == {"CAT1": 0, "CAT2": 41, "FAT": None, "QUIZ": None}
    assert scores(database, BOB) == {"CAT1": 47, "CAT2": 49, "FAT": None, "QUIZ": None}
    assert scores(database, CAROL) == {"CAT1": 5, "CAT2": 6, "FAT": None, "QUIZ": None}
    assert len(get_marks(database, BOB, "BCSE303L").marks) == 4


def test_null_and_zero_marks_stay_different(database: Database) -> None:
    marks = {row.exam_name: row for row in get_marks(database, ALICE, "BCSE303L").marks}
    assert marks["CAT1"].score == 0
    assert marks["CAT1"].score is not None
    assert marks["FAT"].score is None
    assert marks["FAT"].status == "scheduled"
    assert marks["FAT"].has_mark_row is True
    assert marks["QUIZ"].status == "cancelled"
    assert marks["QUIZ"].has_mark_row is False


def test_latest_attempt_by_default_and_chosen_attempt(database: Database) -> None:
    latest = get_marks(database, ALICE, "BCSE303L")
    assert latest.enrollment is not None
    assert (latest.enrollment.semester, latest.enrollment.attempt) == ("2025-WIN", 2)
    assert scores(database, ALICE, attempt=1) == {"CAT1": 12}


def test_course_code_is_normalised(database: Database) -> None:
    assert get_marks(database, BOB, " bcse303l ").status == "ok"


def test_not_enrolled_gives_fixed_reply(database: Database) -> None:
    expected = NOT_ENROLLED.format(course_name="Database Systems", course_code="BCSE302L")
    marks = get_marks(database, BOB, "BCSE302L")
    grades = get_grades(database, BOB, "BCSE302L")
    assert (marks.status, marks.reply, marks.marks) == ("not_enrolled", expected, [])
    assert (grades.status, grades.reply, grades.grade) == ("not_enrolled", expected, None)


def test_missing_attempt_is_not_enrolled(database: Database) -> None:
    assert get_marks(database, BOB, "BCSE303L", attempt=2).status == "not_enrolled"


def test_grades_scoped_to_caller_and_attempt(database: Database) -> None:
    assert get_grades(database, BOB, "BCSE303L").grade == "S"
    assert get_grades(database, CAROL, "BCSE303L").grade == "A"
    alice_latest = get_grades(database, ALICE, "BCSE303L")
    assert (alice_latest.status, alice_latest.grade) == ("ok", None)
    assert get_grades(database, ALICE, "BCSE303L", attempt=1).grade == "F"


def test_student_caller_without_student_id_is_denied(database: Database) -> None:
    with pytest.raises(AccessDeniedError):
        get_marks(database, STUDENT_WITHOUT_RECORD, "BCSE303L")
    with pytest.raises(AccessDeniedError):
        get_grades(database, STUDENT_WITHOUT_RECORD, "BCSE303L")
