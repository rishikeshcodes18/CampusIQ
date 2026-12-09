import logging
import re
from datetime import date
from typing import Literal

from pydantic import ValidationInfo, model_validator

from src.config import Settings
from src.llm.answer import (
    AnswerResult,
    CalcStep,
    ChatClient,
    DataResult,
    LlmAnswer,
    data_caveats,
    fact_results,
    fixed_reply,
    prompt_facts,
    replies_without_facts,
    request_answer,
    scan_warnings,
)
from src.llm.data_text import format_number
from src.llm.prompts import (
    CANT_ANSWER,
    PASS_SENTENCES,
    PASS_SENTENCES_ADMIN,
    RELATIVE_GRADE,
    RULE_MISSING,
    PassOutcome,
    calc_messages,
)
from src.llm.step_check import (
    STEP_TOLERANCE,
    check_steps,
    close_to_any,
    expression_numbers,
    step_tolerance,
)
from src.retrieve.search import SearchResult
from src.rules.store import RuleRow

logger = logging.getLogger(__name__)

GradingType = Literal["absolute", "relative", "unknown"]
COMPARISON = re.compile(r"(?<![-=])[<>]=?|[≤≥]")
OPEN_EXAMS = "open_exams"


class LlmCalcAnswer(LlmAnswer):
    cited_chunk_ids: list[str] = []
    rule_found: bool
    grading_type: GradingType
    steps: list[CalcStep] = []

    @model_validator(mode="after")
    def found_rule_is_cited(self) -> "LlmCalcAnswer":
        if (self.rule_found or self.grading_type != "unknown") and not self.cited_chunk_ids:
            raise ValueError("a found rule or grading type must cite its chunk_id")
        return self

    @model_validator(mode="after")
    def math_has_a_comparison(self) -> "LlmCalcAnswer":
        if not self.rule_found or not self.steps:
            return self
        if not any(COMPARISON.search(step.expression) for step in self.steps):
            raise ValueError(
                "steps must compare the total with a rule value (pass mark, minimum or grade "
                "cutoff) in an expression using >= or <"
            )
        return self

    @model_validator(mode="after")
    def steps_check_out(self, info: ValidationInfo) -> "LlmCalcAnswer":
        if self.rule_found:
            check_steps(self.steps, step_tolerance(info))
        return self


class LlmPassAnswer(LlmCalcAnswer):
    total_so_far: float | None
    pass_mark: float | None
    outcome: PassOutcome | None
    needed_exam: str | None
    needed_score: float | None
    needed_max: float | None

    @model_validator(mode="after")
    def fields_match_steps(self, info: ValidationInfo) -> "LlmPassAnswer":
        if not self.rule_found:
            return self
        if self.total_so_far is None or self.pass_mark is None or self.outcome is None:
            raise ValueError("total_so_far, pass_mark and outcome must be set when rule_found")
        tolerance = step_tolerance(info)
        results = check_steps(self.steps, tolerance)
        if not close_to_any(self.total_so_far, results, tolerance):
            raise ValueError(
                f"total_so_far {self.total_so_far} is not the result of any step. Step results "
                f"are {', '.join(str(result) for result in results)}. Add one step that sums the "
                "scaled scores, and copy its result into total_so_far"
            )
        if not close_to_any(self.pass_mark, expression_numbers(self.steps), tolerance):
            raise ValueError(f"pass_mark {self.pass_mark} is not used in any step")
        open_exams = (info.context or {})[OPEN_EXAMS]
        if self.outcome in ("can_pass", "cannot_pass"):
            self.check_needed(results, tolerance, open_exams)
        else:
            self.check_all_held(open_exams)
        return self

    def check_needed(self, results: list[float], tolerance: float, open_exams: list[str]) -> None:
        if not open_exams:
            raise ValueError(
                f"outcome {self.outcome}, but every exam is held: use passed or failed"
            )
        if self.needed_exam is None or self.needed_score is None or self.needed_max is None:
            raise ValueError(f"outcome {self.outcome} needs needed_exam, needed_score, needed_max")
        if self.needed_exam.upper() not in {exam.upper() for exam in open_exams}:
            raise ValueError(
                f"needed_exam {self.needed_exam} must be an exam not held yet: "
                f"{', '.join(open_exams)}"
            )
        if not close_to_any(self.needed_score, results, tolerance):
            raise ValueError(f"needed_score {self.needed_score} is not the result of any step")
        if not close_to_any(self.needed_max, expression_numbers(self.steps), tolerance):
            raise ValueError(f"needed_max {self.needed_max} is not used in any step")
        above_max = self.needed_score > self.needed_max
        if self.outcome == "can_pass" and above_max:
            raise ValueError(
                f"outcome can_pass, but needed_score {self.needed_score} is above "
                f"needed_max {self.needed_max}"
            )
        if self.outcome == "cannot_pass" and not above_max:
            raise ValueError(
                f"outcome cannot_pass, but needed_score {self.needed_score} is not above "
                f"needed_max {self.needed_max}"
            )

    def check_all_held(self, open_exams: list[str]) -> None:
        if open_exams:
            raise ValueError(
                f"outcome {self.outcome}, but {', '.join(open_exams)} not held yet: "
                "use can_pass or cannot_pass"
            )
        if any(
            value is not None for value in (self.needed_exam, self.needed_score, self.needed_max)
        ):
            raise ValueError(f"outcome {self.outcome} means every exam is held: needed_* are null")
        if self.outcome == "passed" and self.total_so_far < self.pass_mark:
            raise ValueError(
                f"outcome passed, but total_so_far {self.total_so_far} is below "
                f"pass_mark {self.pass_mark}"
            )


def needs_rules(data: list[DataResult]) -> bool:
    return any(result.needs_rules for result in data)


def has_rules_tool(data: list[DataResult], tool: str) -> bool:
    return any(result.needs_rules and result.tool == tool for result in data)


def relative_grade_prediction(parsed: LlmCalcAnswer, data: list[DataResult]) -> bool:
    return parsed.grading_type == "relative" and has_rules_tool(data, "grade_outlook")


def optional_number(value: float | None) -> str:
    return "" if value is None else format_number(value)


def pass_sentence(parsed: LlmPassAnswer, named_student_id: str | None) -> str:
    if parsed.outcome is None:
        return parsed.answer
    templates = PASS_SENTENCES if named_student_id is None else PASS_SENTENCES_ADMIN
    return templates[parsed.outcome].format(
        student_id=named_student_id,
        total_so_far=optional_number(parsed.total_so_far),
        pass_mark=optional_number(parsed.pass_mark),
        needed_exam=parsed.needed_exam or "",
        needed_score=optional_number(parsed.needed_score),
        needed_max=optional_number(parsed.needed_max),
    )


def pass_data(data: list[DataResult]) -> DataResult | None:
    return next(
        (result for result in data if result.needs_rules and result.tool == "pass_check"), None
    )


def worked_answer(parsed: LlmCalcAnswer, data: list[DataResult], with_grade_answer: bool) -> str:
    step_lines = [f"{step.label}: {step.expression} = {step.result}" for step in parsed.steps]
    checked = pass_data(data)
    if not isinstance(parsed, LlmPassAnswer) or checked is None:
        return "\n".join([*step_lines, parsed.answer])
    grade_lines = [parsed.answer] if with_grade_answer else []
    sentence = pass_sentence(parsed, checked.named_student_id)
    return "\n".join([*step_lines, sentence, *grade_lines])


def relative_text_and_steps(
    parsed: LlmCalcAnswer, data: list[DataResult]
) -> tuple[str, list[CalcStep]]:
    logger.info("Relative grading on a grade prediction: replying RELATIVE_GRADE")
    if not has_rules_tool(data, "pass_check"):
        return RELATIVE_GRADE, []
    if not parsed.rule_found:
        return f"{RELATIVE_GRADE}\n\n{RULE_MISSING}", []
    return f"{RELATIVE_GRADE}\n\n{worked_answer(parsed, data, False)}", parsed.steps


def answered_result(
    text: str,
    steps: list[CalcStep],
    parsed: LlmCalcAnswer,
    chunks: list[SearchResult],
    settings: Settings,
    data: list[DataResult],
) -> AnswerResult:
    cited_ids = list(dict.fromkeys(parsed.cited_chunk_ids))
    chunk_ids = {chunk.chunk_id for chunk in chunks}
    return AnswerResult(
        text=text,
        cited_chunk_ids=cited_ids,
        warnings=scan_warnings([i for i in cited_ids if i in chunk_ids], chunks, settings)
        + data_caveats(data),
        answered=True,
        steps=steps,
    )


def model_calc_answer(
    question: str,
    chunks: list[SearchResult],
    today: date,
    client: ChatClient,
    settings: Settings,
    data: list[DataResult],
    rules: list[RuleRow],
) -> AnswerResult:
    if not chunks and not rules:
        logger.info("No rule row or chunk found for a pass or grade question: RULE_MISSING")
        return fixed_reply(RULE_MISSING)
    facts = [prompt_facts(result) for result in fact_results(data)]
    marks_texts = list(
        dict.fromkeys(result.marks_text for result in data if result.marks_text is not None)
    )
    checked = pass_data(data)
    messages = calc_messages(
        question, chunks, today, facts, marks_texts, checked is not None, rules
    )
    allowed_ids = list(dict.fromkeys([*(c.chunk_id for c in chunks), *rule_chunk_ids(rules)]))
    answer_model = LlmCalcAnswer if checked is None else LlmPassAnswer
    context = {
        STEP_TOLERANCE: settings.chat.step_tolerance,
        OPEN_EXAMS: [] if checked is None else checked.open_exams,
    }
    parsed = request_answer(client, messages, allowed_ids, answer_model, context)
    if not isinstance(parsed, LlmCalcAnswer):
        return fixed_reply(CANT_ANSWER)
    if relative_grade_prediction(parsed, data):
        text, steps = relative_text_and_steps(parsed, data)
        return answered_result(text, steps, parsed, chunks, settings, data)
    if not parsed.rule_found:
        logger.info("Answer model found no rule in the chunks: RULE_MISSING")
        return fixed_reply(RULE_MISSING)
    text = worked_answer(parsed, data, has_rules_tool(data, "grade_outlook"))
    return answered_result(text, parsed.steps, parsed, chunks, settings, data)


def rule_chunk_ids(rules: list[RuleRow]) -> list[str]:
    return [row.source_chunk_id for row in rules]


def calc_answer(
    question: str,
    chunks: list[SearchResult],
    today: date,
    client: ChatClient,
    settings: Settings,
    data: list[DataResult],
    rules: list[RuleRow] | None = None,
) -> AnswerResult:
    result = model_calc_answer(question, chunks, today, client, settings, data, rules or [])
    replies = replies_without_facts(data)
    if not replies:
        return result
    return result.model_copy(update={"text": "\n\n".join([*replies, result.text])})
