import argparse
import getpass
import logging
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

from eval.run_data_eval import (
    DataQuestion,
    DataQuestionResult,
    evaluate_data_question,
    failed_data_result,
    search_question_rules,
)
from src.api.auth import authenticate, create_user
from src.cli_args import (
    build_parser,
    check_ingest_flags,
    check_user_flags,
    find_pdfs,
    read_new_password,
    read_questions,
)
from src.cli_eval import run_data_eval_command, run_eval_command, run_llm_eval_command
from src.cli_format import format_reply, format_result
from src.config import Settings, load_settings
from src.data.db import Database
from src.data.seed_sql import load_seed_sql
from src.data.tools import Caller
from src.errors import IdpError, IndexStoreError, LlmError
from src.index.bm25 import BM25Index
from src.index.embed import Embedder
from src.index.store import ChromaStore
from src.ingest.chunk import load_token_counter
from src.ingest.courses import load_courses
from src.ingest.pipeline import IngestOutcome, IngestTools, ingest_pdf
from src.llm.ask import AskServices, answer_question
from src.llm.client import OllamaClient
from src.llm.rewrite import ChatHistory
from src.retrieve.rerank import Reranker
from src.retrieve.search import SearchScope, SearchServices, search
from src.rules.store import active_flags, list_rules

logger = logging.getLogger(__name__)

CLI_USER = "cli"


def print_outcome(outcome: IngestOutcome) -> None:
    if outcome.skipped or outcome.classification is None:
        print(f"  {outcome.file_name}: unchanged, skipped")
        return
    classification = outcome.classification
    for warning in classification.warnings:
        print(f"  WARNING {outcome.file_name}: {warning}")
    if classification.needs_review:
        print(f"  REVIEW {outcome.file_name}: doc_type {classification.doc_type} is uncertain")
    print(
        f"  {outcome.file_name}: {outcome.chunks} chunks, doc_type {classification.doc_type}, "
        f"course {classification.course_code}, {outcome.rules} rules"
    )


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
    failed: list[str] = []
    with Database(settings) as database:
        database.create_schema()
        tools = load_ingest_tools(settings, args.reindex)
        store = tools.store
        for pdf_path in pdf_paths:
            try:
                print_outcome(ingest_pdf(pdf_path, tools, database, args.doc_type))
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


def load_ask_services(settings: Settings, client: OllamaClient) -> AskServices:
    return AskServices(
        search=load_search_services(settings),
        client=client,
        courses=load_courses(settings.paths.courses),
    )


def log_in(settings: Settings, user_id: str) -> Caller:
    password = getpass.getpass(f"Password for {user_id}: ")
    with Database(settings) as database:
        caller = authenticate(database, user_id, password)
    print(f"Logged in as {caller.user_id} ({caller.role})")
    return caller


def ask_questions(
    one_question: str | None, services: AskServices, settings: Settings, caller: Caller | None
) -> int:
    history = ChatHistory(settings)
    history_user = CLI_USER if caller is None else caller.user_id
    questions = [one_question] if one_question else read_questions()
    failed = False
    for question in questions:
        turns = history.recent(history_user)
        try:
            reply = answer_question(question, turns, date.today(), services, settings, caller)
        except LlmError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            failed = True
            continue
        if reply.question != question:
            print(f"(read as: {reply.question})")
        print(format_reply(reply))
        history.add(history_user, reply.question, reply.answer.text)
    return 1 if failed else 0


def run_ask(args: argparse.Namespace, settings: Settings) -> int:
    caller = None if args.user is None else log_in(settings, args.user)
    services = load_ask_services(settings, OllamaClient(settings))
    if caller is None:
        return ask_questions(args.question, services, settings, None)
    with Database(settings) as database:
        return ask_questions(args.question, replace(services, database=database), settings, caller)


def evaluate_or_record_error(
    question: DataQuestion, services: AskServices, settings: Settings
) -> DataQuestionResult:
    rules = search_question_rules(question, settings, services)
    try:
        return evaluate_data_question(question, rules, date.today(), services, settings)
    except LlmError as error:
        logger.warning("Data eval question %s failed: %s", question.id, error)
        return failed_data_result(question, rules, str(error))


def run_rules_list(args: argparse.Namespace, settings: Settings) -> int:
    with Database(settings) as database:
        database.create_schema()
        rows = list_rules(database, args.course)
    for row, active in zip(rows, active_flags(rows), strict=True):
        print(
            f"{'active' if active else 'old':6} {row.course_code or '-':10} {row.rule_type:13} "
            f"{row.exam_name or '-':12} {row.value} {row.unit or ''} "
            f"[{row.source_doc_id} p.{row.page} {row.source_chunk_id}]"
        )
    print(f"{len(rows)} rules.")
    return 0


def run_seed(args: argparse.Namespace, settings: Settings) -> int:
    with Database(settings) as database:
        database.create_schema()
        report = load_seed_sql(database, settings, args.sql)
    print(
        f"Seeded {report.students} students, {report.exams} exams, {report.marks} marks, "
        f"{report.grades} grades."
    )
    return 0


def run_user_add(args: argparse.Namespace, settings: Settings) -> int:
    check_user_flags(args)
    password = read_new_password()
    with Database(settings) as database:
        database.create_schema()
        create_user(database, args.user_id, password, args.role, args.student_id)
    print(f"Created {args.role} user {args.user_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("src").setLevel(logging.INFO)
    try:
        settings = load_settings(args.config)
        if args.command == "ingest":
            return run_ingest(args, settings)
        if args.command == "eval":
            print(run_eval_command(settings, load_search_services))
            return 0
        if args.command == "ask":
            return run_ask(args, settings)
        if args.command == "eval-llm":
            print(run_llm_eval_command(settings, OllamaClient, load_ask_services))
            return 0
        if args.command == "eval-data":
            report = run_data_eval_command(
                settings, OllamaClient, load_ask_services, evaluate_or_record_error
            )
            print(report)
            return 0
        if args.command == "rules-list":
            return run_rules_list(args, settings)
        if args.command == "seed":
            return run_seed(args, settings)
        if args.command == "user":
            return run_user_add(args, settings)
        return run_search(args, settings)
    except IdpError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
