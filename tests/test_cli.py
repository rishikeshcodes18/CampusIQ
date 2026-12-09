from pathlib import Path

import numpy as np
import pymupdf
import pytest
import yaml

from src import cli
from src.config import Settings, load_settings
from src.errors import IdpError, IndexStoreError
from src.index.bm25 import tokenize
from src.ingest import pipeline
from src.ingest.ocr import OcrLine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
VECTOR_SIZE = 64

RULES_LINES = [
    "Academic Regulations",
    "3.2 Attendance. A student must attend at least 75 percent of classes.",
    "3.3 Condonation. Medical leave may be condoned by the dean of academics.",
]
CALENDAR_LINES = [
    "Academic Calendar Winter Semester",
    "Commencement of classes is on 2 January for all programmes.",
    "Last instructional day is on 20 April before the final assessment test.",
]


class HashingEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.models.embedding

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * VECTOR_SIZE
            for token in tokenize(text):
                vector[sum(map(ord, token)) % VECTOR_SIZE] += 1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]


class OverlapReranker:
    def __init__(self, settings: Settings) -> None:
        pass

    def score(self, query: str, texts: list[str]) -> list[float]:
        query_tokens = {token for token in tokenize(query) if len(token) > 3}
        return [
            len(query_tokens & set(tokenize(text))) / max(len(query_tokens), 1) for text in texts
        ]


def count_words(text: str) -> int:
    return len(text.split())


@pytest.fixture(autouse=True)
def fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "Embedder", HashingEmbedder)
    monkeypatch.setattr(cli, "Reranker", OverlapReranker)
    monkeypatch.setattr(cli, "load_token_counter", lambda settings: count_words)


def write_config(tmp_path: Path, embedding_model: str = "test/model-a") -> Path:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["models"]["embedding"] = embedding_model
    raw["paths"]["chroma"] = str(tmp_path / "chroma")
    raw["paths"]["sqlite"] = str(tmp_path / "idp.db")
    raw["paths"]["courses"] = str(FIXTURES / "courses.json")
    config_path = tmp_path / f"config_{embedding_model.replace('/', '_')}.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config_path


def write_pdf(pdf_path: Path, lines: list[str]) -> None:
    document = pymupdf.open()
    page = document.new_page()
    for line_index, line in enumerate(lines):
        page.insert_text((72, 72 + line_index * 20), line, fontsize=9)
    document.save(pdf_path)
    document.close()


@pytest.fixture
def documents(tmp_path: Path) -> Path:
    folder = tmp_path / "documents"
    folder.mkdir()
    write_pdf(folder / "academic_regulations_2024.pdf", RULES_LINES)
    write_pdf(folder / "academic_calendar_winter.pdf", CALENDAR_LINES)
    (folder / "notes.txt").write_text("not a pdf", encoding="utf-8")
    return folder


def chunk_count_line(output: str) -> str:
    return next(line for line in output.splitlines() if line.startswith("Index now holds"))


def test_reingest_keeps_same_chunk_count(
    tmp_path: Path, documents: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_config(tmp_path)
    assert cli.main(["--config", str(config_path), "ingest", str(documents)]) == 0
    first_output = capsys.readouterr().out
    assert "Ingested 2 of 2 files." in first_output
    assert "doc_type rules" in first_output
    assert "doc_type calendar" in first_output

    assert cli.main(["--config", str(config_path), "ingest", str(documents)]) == 0
    second_output = capsys.readouterr().out
    assert chunk_count_line(first_output) == chunk_count_line(second_output)
    assert chunk_count_line(first_output) != "Index now holds 0 chunks."


def test_search_prints_doc_page_scores_and_extract_conf(
    tmp_path: Path, documents: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_config(tmp_path)
    cli.main(["--config", str(config_path), "ingest", str(documents)])
    capsys.readouterr()

    exit_code = cli.main(["--config", str(config_path), "search", "attendance percent classes"])
    output = capsys.readouterr().out
    assert exit_code == 0
    first_result = output.split("[2]")[0]
    assert "[1] doc academic_regulations_2024, page 1" in first_result
    assert "rerank " in first_result and "rrf " in first_result
    assert "bm25 rank 1" in first_result and "vector rank" in first_result
    assert "extract_conf 1.00" in first_result
    assert "75 percent" in first_result


def test_search_scope_and_unrelated_query(
    tmp_path: Path, documents: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_config(tmp_path)
    cli.main(["--config", str(config_path), "ingest", str(documents)])
    capsys.readouterr()

    cli.main(["--config", str(config_path), "search", "attendance", "--doc-type", "calendar"])
    assert "No info found." in capsys.readouterr().out
    cli.main(["--config", str(config_path), "search", "cricket tournament winner"])
    assert "No info found." in capsys.readouterr().out


def test_doc_type_override(
    tmp_path: Path, documents: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_config(tmp_path)
    pdf_path = documents / "academic_calendar_winter.pdf"
    cli.main(["--config", str(config_path), "ingest", str(pdf_path), "--doc-type", "circular"])
    output = capsys.readouterr().out
    assert "Ingested 1 of 1 files." in output
    assert "doc_type circular" in output


def test_model_mismatch_blocks_ingest_until_reindex(
    tmp_path: Path, documents: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["--config", str(write_config(tmp_path)), "ingest", str(documents)])
    capsys.readouterr()
    other_config = write_config(tmp_path, "test/model-b")

    assert cli.main(["--config", str(other_config), "ingest", str(documents)]) == 1
    assert "--reindex" in capsys.readouterr().err
    assert cli.main(["--config", str(other_config), "search", "attendance"]) == 1
    assert "Reindex" in capsys.readouterr().err

    assert cli.main(["--config", str(other_config), "ingest", str(documents), "--reindex"]) == 0
    assert "Ingested 2 of 2 files." in capsys.readouterr().out


class FailingModel:
    def __init__(self, settings: Settings) -> None:
        raise IdpError("model failed to load")


def test_mismatch_on_search_fails_before_loading_models(
    tmp_path: Path, documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli.main(["--config", str(write_config(tmp_path)), "ingest", str(documents)])
    monkeypatch.setattr(cli, "Embedder", FailingModel)
    monkeypatch.setattr(cli, "Reranker", FailingModel)
    with pytest.raises(IndexStoreError):
        cli.run_search(
            cli.build_parser().parse_args(["search", "attendance"]),
            load_settings(write_config(tmp_path, "test/model-b")),
        )


def test_reindex_keeps_index_when_model_load_fails(
    tmp_path: Path,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = write_config(tmp_path)
    cli.main(["--config", str(config_path), "ingest", str(documents)])
    monkeypatch.setattr(cli, "Embedder", FailingModel)
    assert cli.main(["--config", str(config_path), "ingest", str(documents), "--reindex"]) == 1
    capsys.readouterr()
    monkeypatch.setattr(cli, "Embedder", HashingEmbedder)
    cli.main(["--config", str(config_path), "search", "attendance percent classes"])
    assert "[1] doc academic_regulations_2024" in capsys.readouterr().out


def test_flags_that_only_fit_a_file_or_a_folder(
    tmp_path: Path, documents: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_config(tmp_path)
    folder_override = ["ingest", str(documents), "--doc-type", "rules"]
    assert cli.main(["--config", str(config_path), *folder_override]) == 1
    assert "single PDF" in capsys.readouterr().err
    single_reindex = ["ingest", str(documents / "academic_regulations_2024.pdf"), "--reindex"]
    assert cli.main(["--config", str(config_path), *single_reindex]) == 1
    assert "full documents folder" in capsys.readouterr().err


class FakeOcrReader:
    def __init__(self, settings: Settings) -> None:
        pass

    def read_lines(self, page_image: np.ndarray) -> list[OcrLine]:
        return [
            OcrLine(text="Circular on fee payment", score=0.8),
            OcrLine(text="All students are informed the fee payment deadline is moved.", score=0.8),
        ]


def write_scanned_pdf(pdf_path: Path) -> None:
    document = pymupdf.open()
    page = document.new_page()
    grey_scan = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 595, 842), False)
    grey_scan.set_rect(grey_scan.irect, (220, 220, 220))
    page.insert_image(page.rect, pixmap=grey_scan)
    document.save(pdf_path)
    document.close()


def test_scanned_page_goes_through_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pipeline, "PaddleLineReader", FakeOcrReader)
    config_path = write_config(tmp_path)
    pdf_path = tmp_path / "fee_circular.pdf"
    write_scanned_pdf(pdf_path)
    assert cli.main(["--config", str(config_path), "ingest", str(pdf_path)]) == 0
    assert "doc_type circular" in capsys.readouterr().out

    cli.main(["--config", str(config_path), "search", "fee payment deadline"])
    output = capsys.readouterr().out
    assert "[1] doc fee_circular, page 1" in output
    assert "extract_conf 0.80" in output


def test_missing_config_and_empty_folder_fail_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--config", str(tmp_path / "missing.yaml"), "search", "x"]) == 1
    assert "Config file not found" in capsys.readouterr().err
    empty_folder = tmp_path / "empty"
    empty_folder.mkdir()
    assert cli.main(["--config", str(write_config(tmp_path)), "ingest", str(empty_folder)]) == 1
    assert "No PDF files" in capsys.readouterr().out
