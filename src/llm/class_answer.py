import logging
from datetime import date

from src.data.class_tools import ClassMarksResult, class_access_reply, get_class_marks
from src.data.db import Database
from src.data.tools import Caller
from src.llm.answer import (
    AnswerResult,
    CalcStep,
    ChatClient,
    LlmAnswer,
    fixed_reply,
    request_answer,
)
from src.llm.data_text import class_marks_text
from src.llm.prompts import (
    ASK_WHICH_COURSE,
    ASK_WHICH_EXAM,
    CANT_ANSWER,
    NO_INFO,
    RULE_MISSING,
    class_messages,
)
from src.llm.router import Route

logger = logging.getLogger(__name__)

CLASS_INTENT = "class_marks"


class LlmClassAnswer(LlmAnswer):
    cited_chunk_ids: list[str] = []
    steps: list[CalcStep] = []


def is_class_route(route: Route) -> bool:
    return CLASS_INTENT in route.intents


def class_llm_answer(
    question: str, result: ClassMarksResult, today: date, client: ChatClient
) -> AnswerResult:
    if result.exam is None:
        return fixed_reply(CANT_ANSWER)
    marks_text = class_marks_text(result.exam, result.rows, result.class_name)
    messages = class_messages(question, marks_text, today)
    parsed = request_answer(client, messages, [], LlmClassAnswer)
    if not isinstance(parsed, LlmClassAnswer):
        return fixed_reply(CANT_ANSWER)
    if not parsed.steps and result.exam.status != "cancelled":
        logger.warning("Class answer came without steps: refusing it")
        return fixed_reply(CANT_ANSWER)
    step_lines = [f"{step.label}: {step.expression} = {step.result}" for step in parsed.steps]
    return AnswerResult(
        text="\n".join([*step_lines, parsed.answer]),
        cited_chunk_ids=[],
        warnings=[],
        answered=True,
        steps=parsed.steps,
    )


def class_marks_answer(
    question: str,
    route: Route,
    today: date,
    client: ChatClient,
    caller: Caller | None,
    database: Database | None,
) -> AnswerResult:
    if caller is None or database is None:
        return fixed_reply(NO_INFO)
    refusal = class_access_reply(caller)
    if refusal is not None:
        return fixed_reply(refusal)
    if "rules" in route.intents:
        logger.info("Class question needs a rule: rule chunks are not searched here")
        return fixed_reply(RULE_MISSING)
    if route.course_code is None:
        return fixed_reply(ASK_WHICH_COURSE)
    if route.exam_name is None:
        return fixed_reply(ASK_WHICH_EXAM)
    result = get_class_marks(database, caller, route.course_code, route.exam_name, route.class_name)
    if result.reply is not None:
        return fixed_reply(result.reply)
    return class_llm_answer(question, result, today, client)
