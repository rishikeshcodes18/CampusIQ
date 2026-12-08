import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from src.config import Settings
from src.errors import EvalError
from src.llm.ask import AskServices, answer_question
from src.llm.prompts import CONCEPT_LOCATION, NO_INFO, OUT_OF_SCOPE
from src.llm.router import Intent, Route, route_question

logger = logging.getLogger(__name__)

GuardKind = Literal["out_of_scope", "concept", "rule"]
Outcome = Literal["out_of_scope", "location", "no_info", "answered", "other"]
CONCEPT_LOCATION_PREFIX = CONCEPT_LOCATION.split("{locations}")[0]
GUARD_PASS: dict[GuardKind, set[Outcome]] = {
    "out_of_scope": {"out_of_scope"},
    "concept": {"location"},
    "rule": {"answered"},
}

QuestionModel = TypeVar("QuestionModel", bound=BaseModel)


class RouterQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str
    intents: list[Intent]
    course_mention: str | None
    course_code: str | None
    module_no: int | None


class GuardQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    kind: GuardKind


class RouterResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    expected_intents: list[str]
    got_intents: list[str]
    expected_course_code: str | None
    got_course_code: str | None
    expected_module_no: int | None
    got_module_no: int | None
    correct: bool


class GuardResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    kind: GuardKind
    outcome: Outcome
    passed: bool
    answer: str


class LlmEvalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_at: str
    llm_model: str
    router_question_count: int
    router_accuracy: float
    guard_question_count: int
    guard_accuracy: float
    out_of_scope_accuracy: float
    concept_accuracy: float
    concept_no_info_count: int
    rule_accuracy: float
    rule_location_count: int
    router: list[RouterResult]
    guard: list[GuardResult]


def load_question_file(path: Path, model: type[QuestionModel]) -> list[QuestionModel]:
    if not path.is_file():
        raise EvalError(f"Eval questions file not found: {path}")
    try:
        questions = TypeAdapter(list[model]).validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise EvalError(f"Invalid eval questions in {path}: {error}") from error
    if not questions:
        raise EvalError(f"No eval questions in {path}")
    return questions


def router_result(
    question: str,
    route: Route,
    expected_intents: list[Intent],
    expected_course_code: str | None = None,
    expected_module_no: int | None = None,
) -> RouterResult:
    return RouterResult(
        question=question,
        expected_intents=list(expected_intents),
        got_intents=list(route.intents),
        expected_course_code=expected_course_code,
        got_course_code=route.course_code,
        expected_module_no=expected_module_no,
        got_module_no=route.module_no,
        correct=set(route.intents) == set(expected_intents)
        and route.course_code == expected_course_code
        and route.module_no == expected_module_no,
    )


def answer_outcome(text: str, answered: bool) -> Outcome:
    if text == OUT_OF_SCOPE:
        return "out_of_scope"
    if text.startswith(CONCEPT_LOCATION_PREFIX):
        return "location"
    if text == NO_INFO:
        return "no_info"
    return "answered" if answered else "other"


def evaluate_router(
    questions: list[RouterQuestion], services: AskServices, settings: Settings
) -> list[RouterResult]:
    return [
        router_result(
            labelled.question,
            route_question(labelled.question, services.client, services.courses, settings),
            labelled.intents,
            labelled.course_code,
            labelled.module_no,
        )
        for labelled in questions
    ]


def evaluate_guard(
    question: GuardQuestion, today: date, services: AskServices, settings: Settings
) -> GuardResult:
    reply = answer_question(question.question, [], today, services, settings)
    outcome = answer_outcome(reply.answer.text, reply.answer.answered)
    return GuardResult(
        id=question.id,
        question=question.question,
        kind=question.kind,
        outcome=outcome,
        passed=outcome in GUARD_PASS[question.kind],
        answer=reply.answer.text,
    )


def share(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def build_report(
    router: list[RouterResult], guard: list[GuardResult], llm_model: str
) -> LlmEvalReport:
    concept = [result for result in guard if result.kind == "concept"]
    rule = [result for result in guard if result.kind == "rule"]
    guarded = [result for result in guard if result.kind != "rule"]
    return LlmEvalReport(
        run_at=datetime.now().isoformat(timespec="seconds"),
        llm_model=llm_model,
        router_question_count=len(router),
        router_accuracy=share([result.correct for result in router]),
        guard_question_count=len(guarded),
        guard_accuracy=share([result.passed for result in guarded]),
        out_of_scope_accuracy=share(
            [result.passed for result in guard if result.kind == "out_of_scope"]
        ),
        concept_accuracy=share([result.passed for result in concept]),
        concept_no_info_count=sum(result.outcome == "no_info" for result in concept),
        rule_accuracy=share([result.passed for result in rule]),
        rule_location_count=sum(result.outcome == "location" for result in rule),
        router=router,
        guard=guard,
    )


def run_llm_eval(
    router_questions: list[RouterQuestion],
    guard_questions: list[GuardQuestion],
    today: date,
    services: AskServices,
    settings: Settings,
    llm_model: str,
) -> LlmEvalReport:
    router = evaluate_router(router_questions, services, settings)
    guard = [evaluate_guard(question, today, services, settings) for question in guard_questions]
    return build_report(router, guard, llm_model)


def save_llm_report(report: LlmEvalReport, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.run_at.replace(":", "").replace("-", "")
    report_path = results_dir / f"llm_eval_{stamp}.json"
    report_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    from src.cli import main

    sys.exit(main([*sys.argv[1:], "eval-llm"]))
