import logging
from pathlib import Path

import pytest

from src.config import Settings, load_settings
from src.ingest.classify import MULTIPLE_COURSES_WARNING, classify_document
from src.ingest.courses import Course, load_courses
from src.ingest.extract import PageRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


@pytest.fixture(scope="module")
def courses() -> list[Course]:
    return load_courses(FIXTURES / "courses.json")


def text_page(text: str, page_no: int = 1) -> PageRecord:
    return PageRecord(
        page_no=page_no,
        text=text,
        source="text",
        extract_conf=1.0,
        min_digit_conf=1.0,
        ocr_reasons=[],
    )


def fixture_doc_pages(file_name: str) -> list[PageRecord]:
    return [text_page((FIXTURES / "docs" / file_name).read_text(encoding="utf-8"))]


@pytest.mark.parametrize(
    ("file_name", "expected_type", "expected_code"),
    [
        ("academic_regulations_2024.md", "rules", None),
        ("BCSE303L_os.md", "syllabus", "BCSE303L"),
        ("winter_semester_2024.md", "calendar", None),
        ("fat_2023_dbms.md", "pyq", "BCSE302L"),
        ("notice_cat2_rescheduled.md", "circular", None),
    ],
)
def test_five_docs_get_right_type_and_course(
    file_name: str,
    expected_type: str,
    expected_code: str | None,
    courses: list[Course],
    settings: Settings,
) -> None:
    result = classify_document(file_name, fixture_doc_pages(file_name), courses, settings)
    assert result.doc_type == expected_type
    assert result.course_code == expected_code
    assert result.method == "keywords"
    assert not result.needs_review
    assert result.warnings == []


def test_two_course_doc_warns(
    courses: list[Course], settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    pages = [
        text_page("## BCSE303L Operating Systems\n\n### Course Objectives\nProcesses.", 1),
        text_page("## BCSE302L Database Systems\n\n### Course Objectives\nSQL.", 2),
    ]
    with caplog.at_level(logging.WARNING):
        result = classify_document("syllabus_bundle.pdf", pages, courses, settings)
    assert result.doc_type == "syllabus"
    assert result.course_code is None
    assert result.warnings == [MULTIPLE_COURSES_WARNING]
    assert MULTIPLE_COURSES_WARNING in caplog.text


def test_same_code_on_every_page_counts_once(courses: list[Course], settings: Settings) -> None:
    pages = [text_page(f"**BCSE303L** Operating Systems\n\nModule {n}", n) for n in (1, 2, 3)]
    result = classify_document("os_syllabus.pdf", pages, courses, settings)
    assert result.course_code == "BCSE303L"
    assert result.warnings == []


@pytest.mark.parametrize(
    "running_text",
    [
        "Pre-requisite: BCSE302L Database Systems",
        "Students who passed BCSE302L may register.",
        "| BCSE302L | Database Systems | 3 |",
    ],
)
def test_code_in_running_text_or_table_does_not_count(
    running_text: str, courses: list[Course], settings: Settings
) -> None:
    pages = [text_page(f"## BCSE303L Operating Systems\n\n{running_text}\n\n### Module 1")]
    result = classify_document("os_syllabus.pdf", pages, courses, settings)
    assert result.course_code == "BCSE303L"
    assert result.warnings == []


def test_unknown_course_code_warns(courses: list[Course], settings: Settings) -> None:
    pages = [text_page("## BCSE999L Quantum Basket Weaving\n\n### Course Objectives")]
    result = classify_document("syllabus.pdf", pages, courses, settings)
    assert result.course_code is None
    assert result.warnings == ["course code BCSE999L is not in the courses list"]


def test_manual_override_wins(courses: list[Course], settings: Settings) -> None:
    pages = fixture_doc_pages("notice_cat2_rescheduled.md")
    result = classify_document(
        "notice_cat2_rescheduled.md", pages, courses, settings, doc_type_override="rules"
    )
    assert result.doc_type == "rules"
    assert result.doc_type_conf == 1.0
    assert result.method == "manual"
    assert not result.needs_review


def test_doc_without_keywords_needs_review(courses: list[Course], settings: Settings) -> None:
    result = classify_document("scan_0042.pdf", [text_page("Lorem ipsum.")], courses, settings)
    assert result.doc_type is None
    assert result.doc_type_conf == 0.0
    assert result.needs_review


def test_mixed_keywords_lower_confidence(courses: list[Course], settings: Settings) -> None:
    pages = [text_page("Circular: revised syllabus for all courses.")]
    result = classify_document("update.pdf", pages, courses, settings)
    assert result.doc_type_conf == 0.5
    assert result.needs_review


REALISTIC_REGULATIONS_PAGE = """# Academic Regulations

1. Duration of the programme is four years.
2. The academic calendar is issued each semester.
3. Any notice will be posted on the portal.
4. Each course has a module structure.
5. Attendance requirement is 75 percent."""

CURRICULUM_LIST_PAGE = """# Curriculum and Regulations 2024

BCSE202L Data Structures and Algorithms 3 0 0 3
BCSE302L Database Systems 3 0 0 3
BCSE303L Operating Systems 3 0 0 3"""


def test_title_decides_type_despite_other_words_in_body(
    courses: list[Course], settings: Settings
) -> None:
    pages = [text_page(REALISTIC_REGULATIONS_PAGE)]
    result = classify_document("regulations.pdf", pages, courses, settings)
    assert result.doc_type == "rules"
    assert result.doc_type_conf >= settings.confidence.classifier_min
    assert not result.needs_review


def test_body_keywords_used_when_title_has_none(courses: list[Course], settings: Settings) -> None:
    pages = [
        text_page("Sample College\n\nDuration: 3 hours\nMax Marks: 100\nAnswer all questions.")
    ]
    result = classify_document("scan_0042.pdf", pages, courses, settings)
    assert result.doc_type == "pyq"


def test_course_list_in_rules_doc_does_not_warn(courses: list[Course], settings: Settings) -> None:
    pages = [text_page(CURRICULUM_LIST_PAGE)]
    result = classify_document("curriculum.pdf", pages, courses, settings)
    assert result.doc_type == "rules"
    assert result.course_code is None
    assert result.warnings == []


def test_override_to_syllabus_checks_course_headings(
    courses: list[Course], settings: Settings
) -> None:
    pages = [text_page(CURRICULUM_LIST_PAGE)]
    result = classify_document(
        "curriculum.pdf", pages, courses, settings, doc_type_override="syllabus"
    )
    assert result.warnings == [MULTIPLE_COURSES_WARNING]


def test_file_name_counts_toward_type(courses: list[Course], settings: Settings) -> None:
    pages = [text_page("Dates for the coming term are listed below.")]
    result = classify_document("academic_calendar_2025.pdf", pages, courses, settings)
    assert result.doc_type == "calendar"
