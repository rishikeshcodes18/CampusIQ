import logging
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings
from src.ingest.courses import Course, match_course_code
from src.ingest.extract import PageRecord

logger = logging.getLogger(__name__)

DocType = Literal["rules", "syllabus", "calendar", "pyq", "circular"]

DOC_TYPE_KEYWORDS: dict[str, list[str]] = {
    "rules": [
        "regulation",
        "regulations",
        "academic rules",
        "attendance requirement",
        "eligibility",
        "grading system",
        "rules",
    ],
    "syllabus": [
        "syllabus",
        "course objectives",
        "course outcomes",
        "text books",
        "text book",
        "reference books",
        "module",
    ],
    "calendar": [
        "academic calendar",
        "calendar",
        "commencement of classes",
        "last instructional day",
        "holiday",
    ],
    "pyq": [
        "question paper",
        "final assessment test",
        "continuous assessment test",
        "pyq",
        "answer all questions",
        "max marks",
        "maximum marks",
        "duration",
    ],
    "circular": [
        "circular",
        "notice",
        "ref no",
        "all students are informed",
        "hereby informed",
    ],
}
PER_COURSE_DOC_TYPES = {"syllabus", "pyq"}
MULTIPLE_COURSES_WARNING = "multiple courses found, split this PDF"
COURSE_HEADING_REGEX = re.compile(
    r"^[#*_\s]*(?:(?i:course(?:\s*code)?)\s*[:\-]\s*)?\**([A-Z]{4}\d{3}[LPJ])\b",
    re.MULTILINE,
)


class DocClassification(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_type: DocType | None
    doc_type_conf: float = Field(ge=0.0, le=1.0)
    method: Literal["keywords", "manual"]
    needs_review: bool
    course_code: str | None
    warnings: list[str]


def keyword_pattern(keyword: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(keyword)}\b")


def count_keyword_hits(text: str) -> dict[str, int]:
    lowered = text.lower()
    return {
        doc_type: sum(1 for keyword in keywords if keyword_pattern(keyword).search(lowered))
        for doc_type, keywords in DOC_TYPE_KEYWORDS.items()
    }


def file_name_words(file_name: str) -> str:
    return re.sub(r"[_\-.]+", " ", file_name)


def is_title_line(line: str) -> bool:
    return line.startswith("#") or (line.startswith("**") and line.endswith("**"))


def split_title_and_body(page_text: str) -> tuple[str, str]:
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    title_lines = [line for index, line in enumerate(lines) if index == 0 or is_title_line(line)]
    body_lines = [line for line in lines if line not in title_lines]
    return "\n".join(title_lines), "\n".join(body_lines)


def score_doc_types(file_name: str, first_page_text: str) -> dict[str, int]:
    title_text, body_text = split_title_and_body(first_page_text)
    title_hits = count_keyword_hits(f"{file_name_words(file_name)}\n{title_text}")
    if sum(title_hits.values()) > 0:
        return title_hits
    return count_keyword_hits(body_text)


def pick_doc_type(scores: dict[str, int]) -> tuple[DocType | None, float]:
    total_score = sum(scores.values())
    if total_score == 0:
        return None, 0.0
    best_type = max(scores, key=lambda doc_type: scores[doc_type])
    return best_type, scores[best_type] / total_score


def find_course_heading_codes(pages: list[PageRecord]) -> list[str]:
    found_codes: list[str] = []
    for page in pages:
        for match in COURSE_HEADING_REGEX.finditer(page.text):
            code = match.group(1).upper()
            if code not in found_codes:
                found_codes.append(code)
    return found_codes


def resolve_course_code(
    pages: list[PageRecord], courses: list[Course], settings: Settings
) -> tuple[str | None, list[str]]:
    heading_codes = find_course_heading_codes(pages)
    if len(heading_codes) > 1:
        logger.warning("Course codes %s found: %s", heading_codes, MULTIPLE_COURSES_WARNING)
        return None, [MULTIPLE_COURSES_WARNING]
    if not heading_codes:
        return None, []
    course_code = match_course_code(heading_codes[0], courses, settings)
    if course_code is None:
        return None, [f"course code {heading_codes[0]} is not in the courses list"]
    return course_code, []


def classify_document(
    file_name: str,
    pages: list[PageRecord],
    courses: list[Course],
    settings: Settings,
    doc_type_override: DocType | None = None,
) -> DocClassification:
    if doc_type_override is not None:
        doc_type, doc_type_conf, method = doc_type_override, 1.0, "manual"
    else:
        first_page_text = pages[0].text if pages else ""
        doc_type, doc_type_conf = pick_doc_type(score_doc_types(file_name, first_page_text))
        method = "keywords"
    if doc_type is None or doc_type in PER_COURSE_DOC_TYPES:
        course_code, warnings = resolve_course_code(pages, courses, settings)
    else:
        course_code, warnings = None, []
    classification = DocClassification(
        doc_type=doc_type,
        doc_type_conf=doc_type_conf,
        method=method,
        needs_review=doc_type_conf < settings.confidence.classifier_min,
        course_code=course_code,
        warnings=warnings,
    )
    logger.info("Classified %s: %s", file_name, classification)
    return classification
