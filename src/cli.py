import argparse
import logging
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import get_args

from eval.run_eval import load_questions, run_eval, save_report
from eval.run_llm_eval import (
    GuardQuestion,
    RouterQuestion,
    load_question_file,
    run_llm_eval,
    save_llm_report,
)
from src.cli_format import (
    format_eval_report,
    format_llm_eval_report,
    format_reply,
    format_result,
)
from src.config import Settings, load_settings
from src.errors import IdpError, IndexStoreError, LlmError
from src.index.bm25 import BM25Index
from src.index.embed import Embedder
from src.index.store import ChromaStore
from src.ingest.chunk import TokenCounter, chunk_document, load_token_counter
from src.ingest.classify import DocType, classify_document
from src.ingest.courses import Course, load_courses
from src.ingest.extract import extract_pages
from src.ingest.ocr import LineReader, PaddleLineReader, ocr_flagged_pages
from src.llm.ask import AskServices, answer_question
from src.llm.client import OllamaClient
from src.llm.rewrite import ChatHistory
from src.retrieve.rerank import Reranker
from src.retrieve.search import SearchScope, SearchServices, search

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.yaml")
CLI_USER = "cli"


@dataclass
class IngestTools:
    settings: Settings
    store: ChromaStore
    embedder: Embedder
    count_tokens: TokenCounter
    courses: list[Course]
    llm_client: OllamaClient | None = None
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
    try:
        classification = classify_document(
            pdf_path.name, pages, tools.courses, settings, doc_type, tools.llm_client
        )
    except LlmError as error:
        print(f"  WARNING {pdf_path.name}: classifier LLM failed, using keywords: {error}")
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


def load_classifier_llm(settings: Settings) -> OllamaClient | None:
    try:
        return OllamaClient(settings)
    except LlmError as error:
        print(f"  WARNING: classifier LLM fallback is off: {error}")
        return None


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
        llm_client=load_classifier_llm(settings),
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


def run_eval_command(settings: Settings) -> int:
    questions = load_questions(settings.paths.eval_questions)
    report = run_eval(questions, settings, load_search_services(settings))
    report_path = save_report(report, settings.paths.eval_results)
    print(format_eval_report(report, report_path))
    return 0


def load_ask_services(settings: Settings, client: OllamaClient) -> AskServices:
    return AskServices(
        search=load_search_services(settings),
        client=client,
        courses=load_courses(settings.paths.courses),
    )


def read_questions() -> Iterator[str]:
    while True:
        try:
            question = input("ask> ").strip()
        except EOFError:
            return
        if not question:
            return
        yield question


def run_ask(args: argparse.Namespace, settings: Settings) -> int:
    services = load_ask_services(settings, OllamaClient(settings))
    history = ChatHistory(settings)
    questions = [args.question] if args.question else read_questions()
    failed = False
    for question in questions:
        turns = history.recent(CLI_USER)
        try:
            reply = answer_question(question, turns, date.today(), services, settings)
        except LlmError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            failed = True
            continue
        if reply.question != question:
            print(f"(read as: {reply.question})")
        print(format_reply(reply))
        history.add(CLI_USER, reply.question, reply.answer.text)
    return 1 if failed else 0


def run_llm_eval_command(settings: Settings) -> int:
    router_questions = load_question_file(settings.paths.eval_router_questions, RouterQuestion)
    guard_questions = load_question_file(settings.paths.eval_guard_questions, GuardQuestion)
    client = OllamaClient(settings)
    services = load_ask_services(settings, client)
    report = run_llm_eval(
        router_questions, guard_questions, date.today(), services, settings, client.model_name
    )
    report_path = save_llm_report(report, settings.paths.eval_results)
    print(format_llm_eval_report(report, report_path))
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
    ask_parser = commands.add_parser("ask", help="Answer a question; no question starts a chat")
    ask_parser.add_argument("question", nargs="?")
    commands.add_parser("eval-llm", help="Run the router and guard eval on the LLM")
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
        if args.command == "ask":
            return run_ask(args, settings)
        if args.command == "eval-llm":
            return run_llm_eval_command(settings)
        return run_search(args, settings)
    except IdpError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
