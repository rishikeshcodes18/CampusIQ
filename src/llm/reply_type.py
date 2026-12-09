import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.llm.question_words import has_any_phrase, phrase_end, question_tokens

ReplyType = Literal["mark", "grade", "yes_no", "max"]
Direction = Literal["above", "below", "at_least", "at_most"]
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")


class Comparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    direction: Direction
    threshold: float
    percent: bool = False


def direction_phrases(settings: Settings) -> dict[Direction, list[str]]:
    words = settings.question_words
    return {
        "at_least": words.compare_at_least,
        "at_most": words.compare_at_most,
        "above": words.compare_above,
        "below": words.compare_below,
    }


def find_comparison(question: str, settings: Settings) -> Comparison | None:
    tokens = question_tokens(question)
    for direction, phrases in direction_phrases(settings).items():
        end = phrase_end(tokens, phrases)
        if end is None:
            continue
        number = next((t for t in tokens[end:] if NUMBER_PATTERN.fullmatch(t)), None)
        if number is not None:
            percent = "%" in question or has_any_phrase(
                tokens[end:], settings.question_words.percent
            )
            return Comparison(direction=direction, threshold=float(number), percent=percent)
    return None


def pick_reply_type(question: str, settings: Settings) -> ReplyType:
    tokens = question_tokens(question)
    if has_any_phrase(tokens, settings.question_words.grade):
        return "grade"
    if find_comparison(question, settings) is not None:
        return "yes_no"
    max_words = [*settings.question_words.highest, *settings.question_words.lowest]
    if has_any_phrase(tokens, max_words):
        return "max"
    return "mark"


def asks_lowest(question: str, settings: Settings) -> bool:
    return has_any_phrase(question_tokens(question), settings.question_words.lowest)


def asks_difference(question: str, settings: Settings) -> bool:
    return has_any_phrase(question_tokens(question), settings.question_words.difference)
