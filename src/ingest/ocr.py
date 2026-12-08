import logging
import math
import os
from pathlib import Path
from typing import Protocol

import numpy as np
import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings
from src.errors import OcrError
from src.ingest.extract import PageRecord, count_visible_chars, open_pdf

logger = logging.getLogger(__name__)

POINTS_PER_INCH = 72


class OcrLine(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    score: float = Field(ge=0.0, le=1.0)


class OcrPageResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    extract_conf: float = Field(ge=0.0, le=1.0)
    min_digit_conf: float = Field(ge=0.0, le=1.0)


class LineReader(Protocol):
    def read_lines(self, page_image: np.ndarray) -> list[OcrLine]: ...


def clamp_score(score: float) -> float:
    return min(max(float(score), 0.0), 1.0)


class PaddleLineReader:
    def __init__(self, settings: Settings) -> None:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        models = settings.models
        ocr = settings.ocr
        try:
            from paddleocr import PaddleOCR

            self.engine = PaddleOCR(
                lang=models.ocr_lang,
                text_detection_model_name=models.ocr_det,
                text_recognition_model_name=models.ocr_rec,
                device="cpu",
                enable_mkldnn=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_det_limit_side_len=ocr.det_limit_side_len,
                text_det_limit_type=ocr.det_limit_type,
                text_det_thresh=ocr.det_thresh,
                text_det_box_thresh=ocr.det_box_thresh,
                text_det_unclip_ratio=ocr.det_unclip_ratio,
                text_rec_score_thresh=ocr.rec_score_thresh,
            )
        except Exception as error:
            raise OcrError(
                f"Cannot load OCR models {models.ocr_det} and {models.ocr_rec}: {error}"
            ) from error

    def read_lines(self, page_image: np.ndarray) -> list[OcrLine]:
        try:
            page_results = list(self.engine.predict(page_image))
        except Exception as error:
            raise OcrError(f"OCR failed on page image {page_image.shape}: {error}") from error
        lines = []
        for page_result in page_results:
            texts = page_result["rec_texts"]
            scores = page_result["rec_scores"]
            for text, score in zip(texts, scores, strict=True):
                lines.append(OcrLine(text=text, score=clamp_score(score)))
        return lines


def score_ocr_lines(lines: list[OcrLine]) -> OcrPageResult:
    weights = [count_visible_chars(line.text) for line in lines]
    total_weight = sum(weights)
    weighted_score = sum(weight * line.score for weight, line in zip(weights, lines, strict=True))
    extract_conf = weighted_score / total_weight if total_weight else 0.0
    digit_scores = [line.score for line in lines if any(char.isdigit() for char in line.text)]
    return OcrPageResult(
        text="\n".join(line.text for line in lines),
        extract_conf=extract_conf,
        min_digit_conf=min(digit_scores, default=1.0),
    )


def render_zoom(page: pymupdf.Page, dpi: int, max_pixels: int) -> float:
    zoom = dpi / POINTS_PER_INCH
    pixel_count = page.rect.width * zoom * page.rect.height * zoom
    if pixel_count > max_pixels:
        zoom *= math.sqrt(max_pixels / pixel_count)
    return zoom


def render_page_image(page: pymupdf.Page, dpi: int, max_pixels: int) -> np.ndarray:
    zoom = render_zoom(page, dpi, max_pixels)
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False
    )
    rgb_pixels = np.frombuffer(pixmap.samples, dtype=np.uint8)
    rgb_image = rgb_pixels.reshape(pixmap.height, pixmap.width, 3)
    return np.ascontiguousarray(rgb_image[:, :, ::-1])


def ocr_page(
    page: pymupdf.Page, record: PageRecord, reader: LineReader, settings: Settings
) -> PageRecord:
    page_image = render_page_image(page, settings.extract.ocr_dpi, settings.extract.ocr_max_pixels)
    result = score_ocr_lines(reader.read_lines(page_image))
    logger.info(
        "OCR page %d: conf %.3f, min digit conf %.3f",
        record.page_no,
        result.extract_conf,
        result.min_digit_conf,
    )
    return record.model_copy(
        update={
            "text": result.text,
            "source": "ocr",
            "extract_conf": result.extract_conf,
            "min_digit_conf": result.min_digit_conf,
        }
    )


def ocr_flagged_pages(
    pdf_path: Path, records: list[PageRecord], reader: LineReader, settings: Settings
) -> list[PageRecord]:
    if not any(record.needs_ocr for record in records):
        return records
    with open_pdf(pdf_path) as document:
        return [
            ocr_page(document[record.page_no - 1], record, reader, settings)
            if record.needs_ocr
            else record
            for record in records
        ]
