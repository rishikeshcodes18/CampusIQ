import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from src.config import Settings
from src.errors import EvalError
from src.retrieve.search import SearchResult, SearchScope, SearchServices, search

logger = logging.getLogger(__name__)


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


def check_recall_k(settings: Settings) -> None:
    if settings.retrieve.rerank_keep < settings.eval.recall_k:
        raise EvalError(
            f"eval.recall_k is {settings.eval.recall_k} but search keeps only "
            f"retrieve.rerank_keep = {settings.retrieve.rerank_keep} results."
        )


def run_eval(
    questions: list[EvalQuestion], settings: Settings, services: SearchServices
) -> EvalReport:
    check_recall_k(settings)
    question_results = [evaluate_question(question, settings, services) for question in questions]
    hit_ranks = [result.hit_rank for result in question_results]
    k = settings.eval.recall_k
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


if __name__ == "__main__":
    from src.cli import main

    sys.exit(main([*sys.argv[1:], "eval"]))
