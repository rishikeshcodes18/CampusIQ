import json
from pathlib import Path

import pytest

from src.config import Settings, load_settings
from src.errors import CoursesError
from src.ingest.courses import Course, load_courses, match_course_code

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = Path(__file__).resolve().parent / "fixtures" / "courses.json"


@pytest.fixture(scope="module")
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


@pytest.fixture(scope="module")
def courses() -> list[Course]:
    return load_courses(FIXTURE_COURSES_PATH)


def write_courses(tmp_path: Path, raw_courses: list[dict]) -> Path:
    courses_path = tmp_path / "courses.json"
    courses_path.write_text(json.dumps(raw_courses), encoding="utf-8")
    return courses_path


def os_course(**changes: object) -> dict:
    return {
        "code": "BCSE303L",
        "name": "Operating Systems",
        "aliases": ["OS"],
        "credits": 3,
        "grading_type": "relative",
        "course_type": "theory",
        **changes,
    }


@pytest.mark.parametrize("query", ["OS", "operating system", "BCSE303L"])
def test_alias_name_and_code_give_same_code(
    query: str, courses: list[Course], settings: Settings
) -> None:
    assert match_course_code(query, courses, settings) == "BCSE303L"


@pytest.mark.parametrize(
    "query", ["Quantum Basket Weaving", "Data Structures", "XYZ", "BCSE999L", "", "   "]
)
def test_unknown_name_gives_none(query: str, courses: list[Course], settings: Settings) -> None:
    assert match_course_code(query, courses, settings) is None


@pytest.mark.parametrize(
    ("query", "expected_code"),
    [
        ("bcse303l", "BCSE303L"),
        ("  Operating   SYSTEMS ", "BCSE303L"),
        ("os lab", "BCSE303P"),
        ("operating sytem", "BCSE303L"),
        ("Databse Systems", "BCSE302L"),
    ],
)
def test_case_spacing_and_typos_match(
    query: str, expected_code: str, courses: list[Course], settings: Settings
) -> None:
    assert match_course_code(query, courses, settings) == expected_code


@pytest.mark.parametrize(
    ("query", "expected_code"), [("bacse303l", "BCSE303L"), ("BCSE302LL", "BCSE302L")]
)
def test_code_typo_matches_only_with_fuzzy_codes(
    query: str, expected_code: str, courses: list[Course], settings: Settings
) -> None:
    assert match_course_code(query, courses, settings, fuzzy_codes=True) == expected_code
    assert match_course_code(query, courses, settings) is None


@pytest.mark.parametrize("query", ["BCSE303", "BCSE30L", "BCSE999L"])
def test_code_tie_or_far_code_gives_none(
    query: str, courses: list[Course], settings: Settings
) -> None:
    assert match_course_code(query, courses, settings, fuzzy_codes=True) is None


@pytest.mark.parametrize("query", ["BCSE 303L", "bcse-303l", " BCSE 303 L "])
def test_code_with_space_or_hyphen_matches(
    query: str, courses: list[Course], settings: Settings
) -> None:
    assert match_course_code(query, courses, settings) == "BCSE303L"


def settings_with_fuzzy_min(settings: Settings, fuzzy_min: float) -> Settings:
    confidence = settings.confidence.model_copy(update={"alias_fuzzy_min": fuzzy_min})
    return settings.model_copy(update={"confidence": confidence})


def test_missing_lab_never_maps_to_theory_course(courses: list[Course], settings: Settings) -> None:
    loose_settings = settings_with_fuzzy_min(settings, 70)
    assert match_course_code("Database Systems Lab", courses, loose_settings) is None


def test_theory_query_never_maps_to_lab_course(courses: list[Course], settings: Settings) -> None:
    loose_settings = settings_with_fuzzy_min(settings, 70)
    assert match_course_code("Operating Systm", courses, loose_settings) == "BCSE303L"
    assert match_course_code("Operating Systm Labs", courses, loose_settings) == "BCSE303P"


def test_non_utf8_file_is_rejected(tmp_path: Path) -> None:
    courses_path = tmp_path / "courses.json"
    courses_path.write_bytes(b'[{"name": "Syst\xe8mes"}]')
    with pytest.raises(CoursesError, match="Cannot read courses file"):
        load_courses(courses_path)


def test_unreadable_file_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    courses_path = write_courses(tmp_path, [os_course()])

    def refuse_read(self: Path, encoding: str) -> str:
        raise PermissionError("locked by another program")

    monkeypatch.setattr(Path, "read_text", refuse_read)
    with pytest.raises(CoursesError, match="Cannot read courses file"):
        load_courses(courses_path)


def test_shipped_courses_file_loads(settings: Settings) -> None:
    shipped_courses = load_courses(PROJECT_ROOT / settings.paths.courses)
    assert match_course_code("OS", shipped_courses, settings) == "BCSE303L"


def test_duplicate_code_is_rejected(tmp_path: Path) -> None:
    courses_path = write_courses(tmp_path, [os_course(), os_course(aliases=[])])
    with pytest.raises(CoursesError, match="appears more than once"):
        load_courses(courses_path)


def test_alias_shared_by_two_courses_is_rejected(tmp_path: Path) -> None:
    lab = os_course(code="BCSE303P", name="Operating Systems Lab", aliases=["os"])
    courses_path = write_courses(tmp_path, [os_course(), lab])
    with pytest.raises(CoursesError, match="Alias 'os'"):
        load_courses(courses_path)


def test_bad_code_format_is_rejected(tmp_path: Path) -> None:
    courses_path = write_courses(tmp_path, [os_course(code="CSE303")])
    with pytest.raises(CoursesError, match="Invalid courses file"):
        load_courses(courses_path)


def test_missing_courses_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(CoursesError, match="not found"):
        load_courses(tmp_path / "missing.json")
