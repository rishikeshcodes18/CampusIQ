from pathlib import Path

import pymupdf
import pytest

from src.config import Settings, load_settings
from src.errors import ExtractError
from src.ingest.extract import extract_pages, find_ocr_reasons, junk_char_ratio

REAL_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
RULE_TEXT = "3.2 Attendance. A student must attend at least 75 percent of classes in each course."


@pytest.fixture(scope="module")
def settings() -> Settings:
    return load_settings(REAL_CONFIG_PATH)


def add_text_page(document: pymupdf.Document, line: str) -> None:
    page = document.new_page()
    for line_index in range(8):
        page.insert_text((72, 72 + line_index * 20), line)


def add_scanned_page(document: pymupdf.Document) -> None:
    page = document.new_page()
    grey_scan = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 595, 842), False)
    grey_scan.set_rect(grey_scan.irect, (220, 220, 220))
    page.insert_image(page.rect, pixmap=grey_scan)


def save_pdf(document: pymupdf.Document, pdf_path: Path) -> Path:
    document.save(pdf_path)
    document.close()
    return pdf_path


def test_text_pdf_gives_pages_with_conf_one(tmp_path: Path, settings: Settings) -> None:
    document = pymupdf.open()
    add_text_page(document, RULE_TEXT)
    add_text_page(document, "4.1 Grading. Grades follow the approved regulation tables.")
    records = extract_pages(save_pdf(document, tmp_path / "rules.pdf"), settings)

    assert [record.page_no for record in records] == [1, 2]
    for record in records:
        assert record.extract_conf == 1.0
        assert record.min_digit_conf == 1.0
        assert record.source == "text"
        assert not record.needs_ocr
    assert "Attendance" in records[0].text


def test_scanned_page_is_flagged_for_ocr(tmp_path: Path, settings: Settings) -> None:
    document = pymupdf.open()
    add_text_page(document, RULE_TEXT)
    add_scanned_page(document)
    records = extract_pages(save_pdf(document, tmp_path / "mixed.pdf"), settings)

    assert not records[0].needs_ocr
    scanned = records[1]
    assert scanned.needs_ocr
    assert scanned.source == "ocr"
    assert scanned.extract_conf is None
    assert any("images cover" in reason for reason in scanned.ocr_reasons)
    assert any("below" in reason for reason in scanned.ocr_reasons)


def test_letterhead_page_with_full_text_keeps_text(tmp_path: Path, settings: Settings) -> None:
    document = pymupdf.open()
    add_scanned_page(document)
    letterhead_page = document[0]
    for line_index in range(8):
        letterhead_page.insert_text((72, 72 + line_index * 20), RULE_TEXT)
    records = extract_pages(save_pdf(document, tmp_path / "letterhead.pdf"), settings)
    assert not records[0].needs_ocr
    assert records[0].extract_conf == 1.0


def test_scan_with_short_typed_header_is_flagged(tmp_path: Path, settings: Settings) -> None:
    document = pymupdf.open()
    add_scanned_page(document)
    document[0].insert_text(
        (72, 40), "Sample College Academic Regulations 2024, scanned copy of the signed original"
    )
    records = extract_pages(save_pdf(document, tmp_path / "scan_header.pdf"), settings)
    assert records[0].needs_ocr
    assert len(records[0].ocr_reasons) == 1
    assert records[0].ocr_reasons[0].startswith("images cover")


def test_short_text_page_is_flagged(tmp_path: Path, settings: Settings) -> None:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Page 3")
    records = extract_pages(save_pdf(document, tmp_path / "short.pdf"), settings)
    assert records[0].needs_ocr
    assert "text has" in records[0].ocr_reasons[0]


def test_junk_text_is_flagged(settings: Settings) -> None:
    junk_text = "Ru\ufffdes \ue000\ue001 att\ufffdnd\x07nce " * 10
    reasons = find_ocr_reasons(junk_text, image_ratio=0.0, settings=settings)
    assert any("junk chars" in reason for reason in reasons)


def test_clean_text_has_no_junk(settings: Settings) -> None:
    clean_text = f"# Academic Rules\n\n{RULE_TEXT}\n\n| Grade | Points |\n|---|---|\n| S | 10 |\n"
    assert junk_char_ratio(clean_text) == 0.0
    assert find_ocr_reasons(clean_text, image_ratio=0.1, settings=settings) == []


def test_missing_pdf_raises_extract_error(tmp_path: Path, settings: Settings) -> None:
    with pytest.raises(ExtractError, match="Cannot open PDF"):
        extract_pages(tmp_path / "missing.pdf", settings)


def test_password_protected_pdf_raises_extract_error(tmp_path: Path, settings: Settings) -> None:
    document = pymupdf.open()
    add_text_page(document, RULE_TEXT)
    locked_path = tmp_path / "locked.pdf"
    document.save(
        locked_path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner"
    )
    document.close()
    with pytest.raises(ExtractError, match="password protected"):
        extract_pages(locked_path, settings)


def test_broken_pdf_raises_extract_error(tmp_path: Path, settings: Settings) -> None:
    broken_path = tmp_path / "broken.pdf"
    broken_path.write_bytes(b"not a pdf at all")
    with pytest.raises(ExtractError, match="Cannot open PDF"):
        extract_pages(broken_path, settings)
