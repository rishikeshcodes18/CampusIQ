from collections.abc import Callable
from dataclasses import replace
from datetime import date

from eval.run_data_eval import (
    DataQuestion,
    DataQuestionResult,
    build_data_report,
    require_seed_data,
    save_data_report,
)
from eval.run_eval import load_questions, run_eval, save_report
from eval.run_llm_eval import (
    GuardQuestion,
    RouterQuestion,
    load_question_file,
    run_llm_eval,
    save_llm_report,
)
from src.cli_format import format_data_eval_report, format_eval_report, format_llm_eval_report
from src.config import Settings
from src.data.db import Database
from src.llm.ask import AskServices
from src.llm.client import OllamaClient
from src.retrieve.search import SearchServices

SearchLoader = Callable[[Settings], SearchServices]
ClientLoader = Callable[[Settings], OllamaClient]
AskLoader = Callable[[Settings, OllamaClient], AskServices]
Evaluator = Callable[[DataQuestion, AskServices, Settings], DataQuestionResult]


def run_eval_command(settings: Settings, load_search: SearchLoader) -> str:
    questions = load_questions(settings.paths.eval_questions)
    report = run_eval(questions, settings, load_search(settings))
    report_path = save_report(report, settings.paths.eval_results)
    return format_eval_report(report, report_path)


def run_llm_eval_command(
    settings: Settings, load_client: ClientLoader, load_services: AskLoader
) -> str:
    router_questions = load_question_file(settings.paths.eval_router_questions, RouterQuestion)
    guard_questions = load_question_file(settings.paths.eval_guard_questions, GuardQuestion)
    client = load_client(settings)
    services = load_services(settings, client)
    report = run_llm_eval(
        router_questions, guard_questions, date.today(), services, settings, client.model_name
    )
    report_path = save_llm_report(report, settings.paths.eval_results)
    return format_llm_eval_report(report, report_path)


def run_data_eval_command(
    settings: Settings, load_client: ClientLoader, load_services: AskLoader, evaluate: Evaluator
) -> str:
    questions = load_question_file(settings.paths.eval_data_questions, DataQuestion)
    client = load_client(settings)
    with Database(settings) as database:
        require_seed_data(database)
        services = replace(load_services(settings, client), database=database)
        results = [evaluate(question, services, settings) for question in questions]
    report = build_data_report(questions, results, client.model_name, settings.eval.recall_k)
    report_path = save_data_report(report, settings.paths.eval_results)
    return format_data_eval_report(report, report_path)
