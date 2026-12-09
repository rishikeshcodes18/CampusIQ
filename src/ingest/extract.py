import logging
import unicodedata
from pathlib import Path
from typing import Literal

import pymupdf
import pymupdf4llm
from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.errors import ExtractError

logger = logging.getLogger(__name__)

JUNK_CATEGORIES = {"Cc", "Co", "Cn", "Cs"}
ALLOWED_CONTROL_CHARS = {"\n", "\r", "\t"}
REPLACEMENT_CHAR = "\ufffd"


class PageRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    page_no: int
    text: str
    source: Literal["text", "ocr"]
    extract_conf: float | None
    min_digit_conf: float | None
    ocr_reasons: list[str]

    @property
    def needs_ocr(self) -> bool:
        return self.extract_conf is None


def is_junk_char(char: str) -> bool:
    if char == REPLACEMENT_CHAR:
        return True
    if char in ALLOWED_CONTROL_CHARS:
        return False
    return unicodedata.category(char) in JUNK_CATEGORIES


def count_visible_chars(text: str) -> int:
    return sum(1 for char in text if not char.isspace())


def junk_char_ratio(text: str) -> float:
    visible_count = count_visible_chars(text)
    if visible_count == 0:
        return 0.0
    junk_count = sum(1 for char in text if not char.isspace() and is_junk_char(char))
    return junk_count / visible_count


def image_area_ratio(page: pymupdf.Page) -> float:
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    if page_area <= 0:
        return 0.0
    covered_area = 0.0
    for image_info in page.get_image_info():
        visible_box = pymupdf.Rect(image_info["bbox"]) & page_rect
        if not visible_box.is_empty:
            covered_area += visible_box.width * visible_box.height
    return min(covered_area / page_area, 1.0)


def find_ocr_reasons(text: str, image_ratio: float, settings: Settings) -> list[str]:
    limits = settings.extract
    reasons = []
    visible_count = count_visible_chars(text)
    if visible_count < limits.min_text_chars:
        reasons.append(f"text has {visible_count} chars, below {limits.min_text_chars}")
    if image_ratio > limits.max_image_ratio and visible_count < limits.image_page_min_text_chars:
        reasons.append(
            f"images cover {image_ratio:.2f} of page, above {limits.max_image_ratio}, "
            f"and text has {visible_count} chars, below {limits.image_page_min_text_chars}"
        )
    junk_ratio = junk_char_ratio(text)
    if junk_ratio > limits.junk_char_ratio:
        reasons.append(f"junk chars {junk_ratio:.2f} of text, above {limits.junk_char_ratio}")
    return reasons


def build_page_record(page_no: int, text: str, ocr_reasons: list[str]) -> PageRecord:
    if ocr_reasons:
        return PageRecord(
            page_no=page_no,
            text=text,
            source="ocr",
            extract_conf=None,
            min_digit_conf=None,
            ocr_reasons=ocr_reasons,
        )
    return PageRecord(
        page_no=page_no,
        text=text,
        source="text",
        extract_conf=1.0,
        min_digit_conf=1.0,
        ocr_reasons=[],
    )


def open_pdf(pdf_path: Path) -> pymupdf.Document:
    try:
        document = pymupdf.open(stream=pdf_path.read_bytes(), filetype="pdf")
    except (
        FileNotFoundError,
        pymupdf.FileNotFoundError,
        pymupdf.FileDataError,
        pymupdf.EmptyFileError,
    ) as error:
        raise ExtractError(f"Cannot open PDF {pdf_path}: {error}") from error
    if document.needs_pass:
        document.close()
        raise ExtractError(f"PDF {pdf_path} is password protected")
    return document


def extract_pages(pdf_path: Path, settings: Settings) -> list[PageRecord]:
    pymupdf4llm.use_layout(False)
    with open_pdf(pdf_path) as document:
        markdown_pages = pymupdf4llm.to_markdown(document, page_chunks=True, show_progress=False)
        records = []
        for markdown_page in markdown_pages:
            page_no = markdown_page["metadata"]["page"]
            text = markdown_page["text"]
            image_ratio = image_area_ratio(document[page_no - 1])
            ocr_reasons = find_ocr_reasons(text, image_ratio, settings)
            records.append(build_page_record(page_no, text, ocr_reasons))
    flagged_count = sum(1 for record in records if record.needs_ocr)
    logger.info(
        "Extracted %d pages from %s, %d flagged for OCR", len(records), pdf_path, flagged_count
    )
    return records
