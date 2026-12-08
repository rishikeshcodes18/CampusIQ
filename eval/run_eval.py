import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from src.config import Settings, load_settings
from src.errors import EvalError, IdpError
from src.index.bm25 import BM25Index
from src.index.embed import Embedder
from src.index.store import ChromaStore
from src.retrieve.rerank import Reranker
from src.retrieve.search import SearchResult, SearchScope, SearchServices, search

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.yaml")


class EvalQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    expected_doc: str
    expected_page: int


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    page_start: int
    page_end: int
    rerank_score: float


class QuestionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    expected_doc: str
    expected_page: int
    hit_rank: int | None
    retrieved: list[RetrievedChunk]


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_at: str
    embedding_model: str
    reranker_model: str
    k: int
    question_count: int
    recall_at_k: float
    mrr: float
    questions: list[QuestionResult]


def load_questions(questions_path: Path) -> list[EvalQuestion]:
    if not questions_path.is_file():
        raise EvalError(f"Eval questions file not found: {questions_path}")
    try:
        questions = TypeAdapter(list[EvalQuestion]).validate_json(
            questions_path.read_text(encoding="utf-8")
        )
    except ValidationError as error:
        raise EvalError(f"Invalid eval questions in {questions_path}: {error}") from error
    if not questions:
        raise EvalError(f"No eval questions in {questions_path}")
    return questions


def is_hit(result: SearchResult, question: EvalQuestion) -> bool:
    return (
        result.doc_id == question.expected_doc
        and result.page_start <= question.expected_page <= result.page_end
    )


def first_hit_rank(results: list[SearchResult], question: EvalQuestion) -> int | None:
    for rank, result in enumerate(results, start=1):
        if is_hit(result, question):
            return rank
    return None


def recall_at_k(hit_ranks: list[int | None], k: int) -> float:
    hits = sum(1 for rank in hit_ranks if rank is not None and rank <= k)
    return hits / len(hit_ranks)


def mean_reciprocal_rank(hit_ranks: list[int | None]) -> float:
    return sum(1 / rank for rank in hit_ranks if rank is not None) / len(hit_ranks)


def evaluate_question(
    question: EvalQuestion, settings: Settings, services: SearchServices
) -> QuestionResult:
    results = search(question.question, SearchScope(), settings, services)
    return QuestionResult(
        id=question.id,
        question=question.question,
        expected_doc=question.expected_doc,
        expected_page=question.expected_page,
        hit_rank=first_hit_rank(results, question),
        retrieved=[
            RetrievedChunk(
                doc_id=result.doc_id,
                page_start=result.page_start,
                page_end=result.page_end,
                rerank_score=result.rerank_score,
            )
            for result in results
        ],
    )


def run_eval(
    questions: list[EvalQuestion], settings: Settings, services: SearchServices
) -> EvalReport:
    question_results = [evaluate_question(question, settings, services) for question in questions]
    hit_ranks = [result.hit_rank for result in question_results]
    k = settings.retrieve.rerank_keep
    return EvalReport(
        run_at=datetime.now().isoformat(timespec="seconds"),
        embedding_model=settings.models.embedding,
        reranker_model=settings.models.reranker,
        k=k,
        question_count=len(questions),
        recall_at_k=recall_at_k(hit_ranks, k),
        mrr=mean_reciprocal_rank(hit_ranks),
        questions=question_results,
    )


def save_report(report: EvalReport, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.run_at.replace(":", "").replace("-", "")
    report_path = results_dir / f"eval_{stamp}.json"
    report_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report_path


def load_search_services(settings: Settings) -> SearchServices:
    store = ChromaStore(settings, settings.models.embedding)
    if store.model_mismatch_warning:
        raise EvalError(f"{store.model_mismatch_warning} Run ingest with --reindex.")
    return SearchServices(
        store=store,
        bm25=BM25Index(store),
        embedder=Embedder(settings),
        reranker=Reranker(settings),
    )


def print_report(report: EvalReport, report_path: Path) -> None:
    for result in report.questions:
        rank = "miss" if result.hit_rank is None else f"rank {result.hit_rank}"
        print(f"  {result.id} {rank:7} {result.question}")
    print(f"Questions: {report.question_count}")
    print(f"Recall@{report.k}: {report.recall_at_k:.3f}")
    print(f"MRR: {report.mrr:.3f}")
    print(f"Saved results to {report_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_eval")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings(args.config)
        questions = load_questions(settings.paths.eval_questions)
        report = run_eval(questions, settings, load_search_services(settings))
        report_path = save_report(report, settings.paths.eval_results)
    except IdpError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print_report(report, report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
