import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_args

from eval.run_eval import EvalReport, load_questions, run_eval, save_report
from src.config import Settings, load_settings
from src.errors import IdpError, IndexStoreError
from src.index.bm25 import BM25Index
from src.index.embed import Embedder
from src.index.store import ChromaStore
from src.ingest.chunk import TokenCounter, chunk_document, load_token_counter
from src.ingest.classify import DocType, classify_document
from src.ingest.courses import Course, load_courses
from src.ingest.extract import extract_pages
from src.ingest.ocr import LineReader, PaddleLineReader, ocr_flagged_pages
from src.retrieve.rerank import Reranker
from src.retrieve.search import SearchResult, SearchScope, SearchServices, search

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.yaml")
PREVIEW_CHARS = 300


@dataclass
class IngestTools:
    settings: Settings
    store: ChromaStore
    embedder: Embedder
    count_tokens: TokenCounter
    courses: list[Course]
    ocr_reader: LineReader | None = field(default=None)

    def reader(self) -> LineReader:
        if self.ocr_reader is None:
            self.ocr_reader = PaddleLineReader(self.settings)
        return self.ocr_reader


def find_pdfs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise IdpError(f"No file or folder at {path}")
    return sorted(item for item in path.iterdir() if item.suffix.lower() == ".pdf")


def ingest_pdf(pdf_path: Path, tools: IngestTools, doc_type: DocType | None) -> int:
    settings = tools.settings
    pages = extract_pages(pdf_path, settings)
    if any(page.needs_ocr for page in pages):
        pages = ocr_flagged_pages(pdf_path, pages, tools.reader(), settings)
    classification = classify_document(pdf_path.name, pages, tools.courses, settings, doc_type)
    for warning in classification.warnings:
        print(f"  WARNING {pdf_path.name}: {warning}")
    if classification.needs_review:
        print(f"  REVIEW {pdf_path.name}: doc_type {classification.doc_type} is uncertain")
    doc_id = pdf_path.stem
    chunks = chunk_document(
        doc_id, pdf_path.stem, pages, classification, tools.count_tokens, settings
    )
    embeddings = tools.embedder.embed([chunk.text for chunk in chunks])
    tools.store.replace_doc(doc_id, chunks, embeddings)
    print(
        f"  {pdf_path.name}: {len(chunks)} chunks, doc_type {classification.doc_type}, "
        f"course {classification.course_code}"
    )
    return len(chunks)


def check_ingest_flags(args: argparse.Namespace, ingest_path: Path) -> None:
    if ingest_path.is_dir() and args.doc_type is not None:
        raise IdpError("--doc-type overrides one document. Pass a single PDF, not a folder.")
    if not ingest_path.is_dir() and args.reindex:
        raise IdpError("--reindex clears the whole index. Pass the full documents folder.")


def check_model_match(store: ChromaStore) -> None:
    if store.model_mismatch_warning:
        raise IndexStoreError(f"{store.model_mismatch_warning} Run ingest with --reindex.")


def load_ingest_tools(settings: Settings, reindex: bool) -> IngestTools:
    store = ChromaStore(settings, settings.models.embedding)
    if not reindex:
        check_model_match(store)
    tools = IngestTools(
        settings=settings,
        store=store,
        embedder=Embedder(settings),
        count_tokens=load_token_counter(settings),
        courses=load_courses(settings.paths.courses),
    )
    if reindex:
        store.reset()
    return tools


def run_ingest(args: argparse.Namespace, settings: Settings) -> int:
    ingest_path = Path(args.path)
    check_ingest_flags(args, ingest_path)
    pdf_paths = find_pdfs(ingest_path)
    if not pdf_paths:
        print(f"No PDF files in {args.path}")
        return 1
    tools = load_ingest_tools(settings, args.reindex)
    store = tools.store
    failed: list[str] = []
    for pdf_path in pdf_paths:
        try:
            ingest_pdf(pdf_path, tools, args.doc_type)
        except IdpError as error:
            print(f"  FAILED {pdf_path.name}: {error}", file=sys.stderr)
            failed.append(pdf_path.name)
    print(f"Ingested {len(pdf_paths) - len(failed)} of {len(pdf_paths)} files.")
    print(f"Index now holds {store.count()} chunks.")
    return 1 if failed else 0


def format_rank(rank: int | None) -> str:
    return "-" if rank is None else str(rank)


def format_result(position: int, result: SearchResult) -> str:
    pages = (
        str(result.page_start)
        if result.page_start == result.page_end
        else f"{result.page_start}-{result.page_end}"
    )
    preview = " ".join(result.text.split())[:PREVIEW_CHARS]
    return "\n".join(
        [
            f"[{position}] doc {result.file_name or result.doc_id}, page {pages}, "
            f"chunk {result.chunk_id}",
            f"    heading: {result.heading_path}",
            f"    rerank {result.rerank_score:.3f}, rrf {result.rrf_score:.4f}, "
            f"bm25 rank {format_rank(result.bm25_rank)}, "
            f"vector rank {format_rank(result.vector_rank)}, "
            f"extract_conf {result.extract_conf:.2f}",
            f"    {preview}",
        ]
    )


def load_search_services(settings: Settings) -> SearchServices:
    store = ChromaStore(settings, settings.models.embedding)
    check_model_match(store)
    return SearchServices(
        store=store,
        bm25=BM25Index(store, settings),
        embedder=Embedder(settings),
        reranker=Reranker(settings),
    )


def run_search(args: argparse.Namespace, settings: Settings) -> int:
    services = load_search_services(settings)
    scope = SearchScope(doc_type=args.doc_type, course_code=args.course, module_no=args.module)
    results = search(args.query, scope, settings, services)
    if not results:
        print("No info found.")
        return 0
    for position, result in enumerate(results, start=1):
        print(format_result(position, result))
    return 0


def print_eval_report(report: EvalReport, report_path: Path) -> None:
    for result in report.questions:
        rank = "miss" if result.hit_rank is None else f"rank {result.hit_rank}"
        print(f"  {result.id} {rank:7} {result.question}")
    print(f"Questions: {report.question_count}")
    print(f"Recall@{report.k}: {report.recall_at_k:.3f}")
    print(f"MRR: {report.mrr:.3f}")
    print(f"Saved results to {report_path}")


def run_eval_command(settings: Settings) -> int:
    questions = load_questions(settings.paths.eval_questions)
    report = run_eval(questions, settings, load_search_services(settings))
    report_path = save_report(report, settings.paths.eval_results)
    print_eval_report(report, report_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    doc_types = list(get_args(DocType))
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Ingest a PDF or a folder of PDFs")
    ingest.add_argument("path")
    ingest.add_argument("--doc-type", choices=doc_types, help="Override the classifier")
    ingest.add_argument("--reindex", action="store_true", help="Clear the index first")
    search_parser = commands.add_parser("search", help="Search the index")
    search_parser.add_argument("query")
    search_parser.add_argument("--doc-type", choices=doc_types)
    search_parser.add_argument("--course")
    search_parser.add_argument("--module", type=int)
    commands.add_parser("eval", help="Run the retrieval eval: Recall@k and MRR")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("src").setLevel(logging.INFO)
    try:
        settings = load_settings(args.config)
        if args.command == "ingest":
            return run_ingest(args, settings)
        if args.command == "eval":
            return run_eval_command(settings)
        return run_search(args, settings)
    except IdpError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
