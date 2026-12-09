import json
from pathlib import Path

import pymupdf
import pytest
import yaml

from eval import run_eval
from src import cli
from src.config import Settings, load_settings
from src.errors import EvalError
from src.index.bm25 import tokenize
from src.retrieve.search import SearchResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
VECTOR_SIZE = 64

REGULATION_PAGES = [
    ["Academic Regulations", "1 Scope. These regulations apply to all undergraduate programmes."],
    ["3 Attendance", "A student must attend at least 75 percent of classes in each course."],
]
CIRCULAR_PAGES = [["CIRCULAR", "The tuition fee deadline is moved and a late fee applies."]]

QUESTIONS = [
    {
        "id": "q1",
        "question": "attendance percent classes",
        "expected_doc": "regs",
        "expected_page": 2,
    },
    {
        "id": "q2",
        "question": "tuition fee deadline",
        "expected_doc": "fee_circular",
        "expected_page": 1,
    },
    {
        "id": "q3",
        "question": "undergraduate programmes scope",
        "expected_doc": "regs",
        "expected_page": 2,
    },
    {
        "id": "q4",
        "question": "cricket tournament winner",
        "expected_doc": "regs",
        "expected_page": 1,
    },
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


@pytest.fixture(autouse=True)
def fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "Embedder", HashingEmbedder)
    monkeypatch.setattr(cli, "Reranker", OverlapReranker)
    monkeypatch.setattr(cli, "load_token_counter", lambda settings: lambda text: len(text.split()))


def write_pdf(pdf_path: Path, pages: list[list[str]]) -> None:
    document = pymupdf.open()
    for lines in pages:
        page = document.new_page()
        for line_index, line in enumerate(lines):
            page.insert_text((72, 72 + line_index * 20), line, fontsize=9)
    document.save(pdf_path)
    document.close()


def write_config(tmp_path: Path, questions: list[dict[str, object]], rerank_keep: int = 5) -> Path:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["models"]["embedding"] = "test/model-a"
    raw["paths"]["chroma"] = str(tmp_path / "chroma")
    raw["paths"]["courses"] = str(FIXTURES / "courses.json")
    raw["paths"]["eval_questions"] = str(tmp_path / "questions.json")
    raw["paths"]["eval_results"] = str(tmp_path / "results")
    raw["chunk"]["min_tokens"] = 1
    raw["retrieve"]["rerank_keep"] = rerank_keep
    (tmp_path / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config_path


def make_result(doc_id: str, page_start: int, page_end: int) -> SearchResult:
    return SearchResult(
        chunk_id=f"{doc_id}-{page_start}",
        text="text",
        doc_id=doc_id,
        file_name=None,
        page_start=page_start,
        page_end=page_end,
        heading_path="",
        extract_conf=1.0,
        bm25_rank=None,
        vector_rank=None,
        rrf_score=0.0,
        rerank_score=1.0,
    )


def test_hit_needs_same_doc_and_page_inside_range() -> None:
    question = run_eval.EvalQuestion(id="q", question="x", expected_doc="regs", expected_page=3)
    results = [make_result("other", 3, 3), make_result("regs", 1, 2), make_result("regs", 2, 4)]
    assert run_eval.first_hit_rank(results, question) == 3
    assert run_eval.first_hit_rank(results[:2], question) is None


def test_recall_and_mrr_match_hand_values() -> None:
    hit_ranks = [1, 2, None, 5]
    assert run_eval.recall_at_k(hit_ranks, 5) == pytest.approx(0.75)
    assert run_eval.recall_at_k(hit_ranks, 1) == pytest.approx(0.25)
    assert run_eval.mean_reciprocal_rank(hit_ranks) == pytest.approx((1 + 0.5 + 0 + 0.2) / 4)


def test_eval_prints_recall_and_mrr_and_saves_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    write_pdf(documents / "regs.pdf", REGULATION_PAGES)
    write_pdf(documents / "fee_circular.pdf", CIRCULAR_PAGES)
    config_path = write_config(tmp_path, QUESTIONS)
    assert cli.main(["--config", str(config_path), "ingest", str(documents)]) == 0
    capsys.readouterr()

    assert cli.main(["--config", str(config_path), "eval"]) == 0
    output = capsys.readouterr().out
    assert "Recall@5: 0.750" in output
    assert "MRR: 0.562" in output

    saved = list((tmp_path / "results").glob("eval_*.json"))
    assert len(saved) == 1
    report = json.loads(saved[0].read_text(encoding="utf-8"))
    assert report["question_count"] == 4
    assert report["recall_at_k"] == pytest.approx(0.75)
    assert report["mrr"] == pytest.approx((1 + 1 + 0.25 + 0) / 4)
    ranks = {row["id"]: row["hit_rank"] for row in report["questions"]}
    assert ranks == {"q1": 1, "q2": 1, "q3": 4, "q4": None}


def test_bad_questions_file_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_config(tmp_path, [{"id": "q1", "question": "x"}])
    assert cli.main(["--config", str(config_path), "eval"]) == 1
    assert "Invalid eval questions" in capsys.readouterr().err
    with pytest.raises(EvalError):
        run_eval.load_questions(tmp_path / "missing.json")


def test_recall_k_above_rerank_keep_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_config(tmp_path, QUESTIONS, rerank_keep=3)
    assert cli.main(["--config", str(config_path), "eval"]) == 1
    assert "eval.recall_k is 5" in capsys.readouterr().err


def load_project_settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


def test_project_questions_file_has_twenty_valid_questions() -> None:
    settings = load_project_settings()
    questions = run_eval.load_questions(PROJECT_ROOT / settings.paths.eval_questions)
    assert len(questions) == 20
    assert len({question.id for question in questions}) == 20
    assert settings.eval.recall_k <= settings.retrieve.rerank_keep


def test_project_questions_point_at_existing_documents() -> None:
    settings = load_project_settings()
    documents = PROJECT_ROOT / settings.paths.documents
    if not documents.is_dir():
        pytest.skip(f"No documents folder at {documents}")
    doc_ids = {pdf.stem for pdf in documents.iterdir() if pdf.suffix.lower() == ".pdf"}
    questions = run_eval.load_questions(PROJECT_ROOT / settings.paths.eval_questions)
    missing = {question.expected_doc for question in questions} - doc_ids
    assert not missing, f"Eval questions name documents not in {documents}: {missing}"
