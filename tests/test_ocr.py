import os
import sys
import types
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from src.config import Settings, load_settings
from src.errors import OcrError
from src.ingest.extract import extract_pages
from src.ingest.ocr import (
    OcrLine,
    PaddleLineReader,
    ocr_flagged_pages,
    render_page_image,
    score_ocr_lines,
)

REAL_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
A4_WIDTH_POINTS = 595
POINTS_PER_INCH = 72


class FakeLineReader:
    def __init__(self, lines: list[OcrLine]) -> None:
        self.lines = lines
        self.image_shapes: list[tuple[int, ...]] = []

    def read_lines(self, page_image: np.ndarray) -> list[OcrLine]:
        self.image_shapes.append(page_image.shape)
        return self.lines


@pytest.fixture(scope="module")
def settings() -> Settings:
    return load_settings(REAL_CONFIG_PATH)


def build_text_and_scanned_pdf(pdf_path: Path) -> Path:
    document = pymupdf.open()
    text_page = document.new_page(width=A4_WIDTH_POINTS, height=842)
    for line_index in range(8):
        text_page.insert_text(
            (72, 72 + line_index * 20),
            "3.2 Attendance. Students must attend 75 percent of classes.",
        )
    scanned_page = document.new_page(width=A4_WIDTH_POINTS, height=842)
    grey_scan = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 595, 842), False)
    grey_scan.set_rect(grey_scan.irect, (220, 220, 220))
    scanned_page.insert_image(scanned_page.rect, pixmap=grey_scan)
    document.save(pdf_path)
    document.close()
    return pdf_path


def test_scanned_page_gets_text_conf_and_digit_conf(tmp_path: Path, settings: Settings) -> None:
    pdf_path = build_text_and_scanned_pdf(tmp_path / "mixed.pdf")
    records = extract_pages(pdf_path, settings)
    assert [record.needs_ocr for record in records] == [False, True]

    reader = FakeLineReader(
        [
            OcrLine(text="Attendance rules", score=0.96),
            OcrLine(text="Minimum 75 percent", score=0.81),
            OcrLine(text="per course", score=0.92),
        ]
    )
    result = ocr_flagged_pages(pdf_path, records, reader, settings)

    assert result[0] == records[0]
    scanned = result[1]
    assert scanned.page_no == 2
    assert scanned.source == "ocr"
    assert scanned.text == "Attendance rules\nMinimum 75 percent\nper course"
    assert scanned.extract_conf is not None
    assert scanned.extract_conf < 1.0
    assert scanned.min_digit_conf == 0.81
    assert not scanned.needs_ocr
    assert scanned.ocr_reasons == records[1].ocr_reasons


def test_large_page_is_capped_at_max_pixels(tmp_path: Path, settings: Settings) -> None:
    pdf_path = build_text_and_scanned_pdf(tmp_path / "mixed.pdf")
    reader = FakeLineReader([OcrLine(text="Rules", score=0.9)])
    ocr_flagged_pages(pdf_path, extract_pages(pdf_path, settings), reader, settings)

    assert len(reader.image_shapes) == 1
    height, width, channels = reader.image_shapes[0]
    full_dpi_width = round(A4_WIDTH_POINTS * settings.extract.ocr_dpi / POINTS_PER_INCH)
    assert width < full_dpi_width
    assert height * width <= settings.extract.ocr_max_pixels * 1.01
    assert height * width >= settings.extract.ocr_max_pixels * 0.98
    assert channels == 3


def test_small_page_renders_at_configured_dpi(settings: Settings) -> None:
    document = pymupdf.open()
    small_page = document.new_page(width=200, height=100)
    image = render_page_image(small_page, settings.extract.ocr_dpi, settings.extract.ocr_max_pixels)
    expected_width = round(200 * settings.extract.ocr_dpi / POINTS_PER_INCH)
    assert abs(image.shape[1] - expected_width) <= 1


def test_text_only_pdf_skips_reader(tmp_path: Path, settings: Settings) -> None:
    document = pymupdf.open()
    page = document.new_page()
    for line_index in range(8):
        page.insert_text((72, 72 + line_index * 20), "4.1 Grading follows the regulation tables.")
    pdf_path = tmp_path / "text.pdf"
    document.save(pdf_path)
    document.close()
    records = extract_pages(pdf_path, settings)
    reader = FakeLineReader([])
    assert ocr_flagged_pages(pdf_path, records, reader, settings) == records
    assert reader.image_shapes == []


class FakePaddleEngine:
    def __init__(self, page_results: list[dict[str, list]]) -> None:
        self.page_results = page_results

    def predict(self, page_image: np.ndarray) -> list[dict[str, list]]:
        return self.page_results


class AcceptingPaddleEngine:
    def __init__(self, **engine_options: object) -> None:
        self.engine_options = engine_options


class FailingPaddleEngine:
    def __init__(self, **engine_options: object) -> None:
        raise RuntimeError("model download failed")

    def predict(self, page_image: np.ndarray) -> list[dict[str, list]]:
        raise RuntimeError("predictor crashed")


def reader_with_engine(engine: object) -> PaddleLineReader:
    reader = PaddleLineReader.__new__(PaddleLineReader)
    reader.engine = engine
    return reader


def install_fake_paddleocr(monkeypatch: pytest.MonkeyPatch, engine_class: type) -> None:
    fake_module = types.ModuleType("paddleocr")
    fake_module.PaddleOCR = engine_class
    monkeypatch.setitem(sys.modules, "paddleocr", fake_module)


def test_model_load_failure_raises_ocr_error(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    install_fake_paddleocr(monkeypatch, FailingPaddleEngine)
    with pytest.raises(OcrError, match=settings.models.ocr_det):
        PaddleLineReader(settings)


def test_predict_failure_raises_ocr_error() -> None:
    reader = reader_with_engine(FailingPaddleEngine.__new__(FailingPaddleEngine))
    with pytest.raises(OcrError, match="OCR failed"):
        reader.read_lines(np.zeros((10, 10, 3), dtype=np.uint8))


def test_scores_outside_unit_range_are_clamped() -> None:
    engine = FakePaddleEngine(
        [{"rec_texts": ["Pass mark 40", "Grades"], "rec_scores": [1.0000001, -0.0001]}]
    )
    lines = reader_with_engine(engine).read_lines(np.zeros((10, 10, 3), dtype=np.uint8))
    assert [line.score for line in lines] == [1.0, 0.0]


def test_model_source_check_is_disabled_unless_set(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    monkeypatch.delenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", raising=False)
    install_fake_paddleocr(monkeypatch, AcceptingPaddleEngine)
    reader = PaddleLineReader(settings)
    assert isinstance(reader.engine, AcceptingPaddleEngine)
    assert os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] == "True"


def test_detection_settings_come_from_config(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    install_fake_paddleocr(monkeypatch, AcceptingPaddleEngine)
    engine_options = PaddleLineReader(settings).engine.engine_options
    ocr = settings.ocr
    assert engine_options["text_det_limit_side_len"] == ocr.det_limit_side_len
    assert engine_options["text_det_limit_type"] == ocr.det_limit_type
    assert engine_options["text_det_thresh"] == ocr.det_thresh
    assert engine_options["text_det_box_thresh"] == ocr.det_box_thresh
    assert engine_options["text_det_unclip_ratio"] == ocr.det_unclip_ratio
    assert engine_options["text_rec_score_thresh"] == ocr.rec_score_thresh


def test_conf_is_weighted_by_char_count() -> None:
    result = score_ocr_lines([OcrLine(text="abcdefgh", score=1.0), OcrLine(text="ab", score=0.5)])
    assert result.extract_conf == pytest.approx((8 * 1.0 + 2 * 0.5) / 10)


def test_no_digit_lines_gives_digit_conf_one() -> None:
    result = score_ocr_lines([OcrLine(text="Attendance rules", score=0.7)])
    assert result.min_digit_conf == 1.0


def test_lowest_digit_line_score_is_kept() -> None:
    result = score_ocr_lines(
        [
            OcrLine(text="Pass mark 40", score=0.88),
            OcrLine(text="Grade table", score=0.5),
            OcrLine(text="CAT weight 30", score=0.93),
        ]
    )
    assert result.min_digit_conf == 0.88


def test_empty_ocr_gives_zero_conf() -> None:
    result = score_ocr_lines([])
    assert result.text == ""
    assert result.extract_conf == 0.0
    assert result.min_digit_conf == 1.0
