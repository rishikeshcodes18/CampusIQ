import json
import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter, ValidationError
from rapidfuzz import fuzz, process

from src.config import Settings
from src.errors import CoursesError

logger = logging.getLogger(__name__)

COURSE_CODE_PATTERN = r"^[A-Z]{4}\d{3}[LPJ]$"
LAB_WORDS = {"lab", "labs", "laboratory"}


class Course(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(pattern=COURSE_CODE_PATTERN)
    name: str = Field(min_length=1)
    aliases: list[str]
    credits: PositiveInt
    grading_type: Literal["absolute", "relative"]
    course_type: Literal["theory", "lab", "project"]


def normalize_name(text: str) -> str:
    return " ".join(text.lower().split())


def compact_code(text: str) -> str:
    return re.sub(r"[\s-]", "", normalize_name(text)).upper()


def mentions_lab(normalized_text: str) -> bool:
    return any(word in LAB_WORDS for word in normalized_text.split())


def alias_map(courses: list[Course]) -> dict[str, str]:
    code_by_alias: dict[str, str] = {}
    for course in courses:
        for alias in {normalize_name(name) for name in [course.name, *course.aliases]}:
            if alias in code_by_alias:
                raise CoursesError(
                    f"Alias '{alias}' is used by both {code_by_alias[alias]} and {course.code}"
                )
            code_by_alias[alias] = course.code
    return code_by_alias


def check_unique_codes(courses: list[Course]) -> None:
    seen_codes: set[str] = set()
    for course in courses:
        if course.code in seen_codes:
            raise CoursesError(f"Course code {course.code} appears more than once")
        seen_codes.add(course.code)


def load_courses(courses_path: Path) -> list[Course]:
    if not courses_path.is_file():
        raise CoursesError(f"Courses file not found: {courses_path}")
    try:
        raw_text = courses_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise CoursesError(f"Cannot read courses file {courses_path}: {error}") from error
    try:
        courses = TypeAdapter(list[Course]).validate_python(json.loads(raw_text))
    except (json.JSONDecodeError, ValidationError) as error:
        raise CoursesError(f"Invalid courses file {courses_path}: {error}") from error
    check_unique_codes(courses)
    alias_map(courses)
    logger.info("Loaded %d courses from %s", len(courses), courses_path)
    return courses


def unique_near_code(compact_query: str, codes: list[str], settings: Settings) -> str | None:
    matches = process.extract(
        compact_query,
        codes,
        scorer=fuzz.ratio,
        score_cutoff=settings.confidence.alias_fuzzy_min,
        limit=2,
    )
    if not matches:
        return None
    if len(matches) > 1 and matches[1][1] == matches[0][1]:
        logger.info(
            "Code '%s' is as near to %s as to %s: no match",
            compact_query,
            matches[0][0],
            matches[1][0],
        )
        return None
    logger.info("Fuzzy code match '%s' -> '%s' (score %.1f)", compact_query, *matches[0][:2])
    return matches[0][0]


def match_course_code(
    query: str, courses: list[Course], settings: Settings, fuzzy_codes: bool = False
) -> str | None:
    normalized_query = normalize_name(query)
    if not normalized_query:
        return None
    codes = sorted(course.code for course in courses)
    compact_query = compact_code(query)
    if compact_query in codes:
        return compact_query
    code_by_alias = alias_map(courses)
    if normalized_query in code_by_alias:
        return code_by_alias[normalized_query]
    near_code = unique_near_code(compact_query, codes, settings) if fuzzy_codes else None
    if near_code is not None:
        return near_code
    query_is_lab = mentions_lab(normalized_query)
    same_kind_aliases = [alias for alias in code_by_alias if mentions_lab(alias) == query_is_lab]
    best_match = process.extractOne(
        normalized_query,
        same_kind_aliases,
        scorer=fuzz.ratio,
        score_cutoff=settings.confidence.alias_fuzzy_min,
    )
    if best_match is None:
        return None
    matched_alias, score, _ = best_match
    logger.info("Fuzzy course match '%s' -> '%s' (score %.1f)", query, matched_alias, score)
    return code_by_alias[matched_alias]
