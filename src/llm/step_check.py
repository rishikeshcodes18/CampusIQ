import operator
import re
from collections.abc import Callable

from pydantic import ValidationInfo

from src.llm.answer import CalcStep

STEP_TOLERANCE = "step_tolerance"
NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")
SIGNED_NUMBER = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)")
TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?|\.\d+)|(<=|>=|[-+*/()<>≤≥]))")
COMPARISONS: dict[str, Callable[[float, float], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "≤": operator.le,
    "≥": operator.ge,
}
Parsed = tuple[float, int]


def step_tolerance(info: ValidationInfo) -> float:
    return (info.context or {})[STEP_TOLERANCE]


def tokenize(expression: str) -> list[str]:
    text = expression.strip()
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = TOKEN.match(text, position)
        if match is None:
            raise ValueError(
                f"'{text[position:]}' is not a number, + - * /, a parenthesis or a comparison"
            )
        tokens.append(match.group(1) or match.group(2))
        position = match.end()
    return tokens


def token_at(tokens: list[str], index: int) -> str:
    if index >= len(tokens):
        raise ValueError("the expression ends too early")
    return tokens[index]


def parse_factor(tokens: list[str], index: int) -> Parsed:
    token = token_at(tokens, index)
    if token in ("+", "-"):
        value, index = parse_factor(tokens, index + 1)
        return (-value if token == "-" else value), index
    if token == "(":
        value, index = parse_sum(tokens, index + 1)
        if index >= len(tokens) or tokens[index] != ")":
            raise ValueError("a parenthesis is not closed")
        return value, index + 1
    if NUMBER.fullmatch(token):
        return float(token), index + 1
    raise ValueError(f"unexpected '{token}'")


def parse_product(tokens: list[str], index: int) -> Parsed:
    value, index = parse_factor(tokens, index)
    while index < len(tokens) and tokens[index] in ("*", "/"):
        right, next_index = parse_factor(tokens, index + 1)
        if tokens[index] == "/" and right == 0:
            raise ValueError("division by zero")
        value = value / right if tokens[index] == "/" else value * right
        index = next_index
    return value, index


def parse_sum(tokens: list[str], index: int) -> Parsed:
    value, index = parse_product(tokens, index)
    while index < len(tokens) and tokens[index] in ("+", "-"):
        right, next_index = parse_product(tokens, index + 1)
        value = value - right if tokens[index] == "-" else value + right
        index = next_index
    return value, index


def evaluate_expression(expression: str) -> float | bool:
    tokens = tokenize(expression)
    if not tokens:
        raise ValueError("the expression is empty")
    value, index = parse_sum(tokens, 0)
    holds: bool | None = None
    while index < len(tokens) and tokens[index] in COMPARISONS:
        right, next_index = parse_sum(tokens, index + 1)
        holds = (holds is not False) and COMPARISONS[tokens[index]](value, right)
        value, index = right, next_index
    if index < len(tokens):
        raise ValueError(f"unexpected '{tokens[index]}'")
    return value if holds is None else holds


def claimed_truth(result: str) -> bool:
    lowered = result.lower()
    if lowered not in ("true", "false"):
        raise ValueError(f"a comparison's result must be true or false, not '{result}'")
    return lowered == "true"


def claimed_number(result: str) -> float:
    if not SIGNED_NUMBER.fullmatch(result):
        raise ValueError(f"result '{result}' is not a plain number")
    return float(result)


def checked_step_value(step: CalcStep, tolerance: float) -> float | None:
    computed = evaluate_expression(step.expression)
    if isinstance(computed, bool):
        if claimed_truth(step.result) != computed:
            raise ValueError(f"{step.expression} is {str(computed).lower()}, not {step.result}")
        return None
    claimed = claimed_number(step.result)
    if abs(computed - claimed) > tolerance:
        raise ValueError(f"{step.expression} gives {round(computed, 4)}, not {step.result}")
    return claimed


def check_steps(steps: list[CalcStep], tolerance: float) -> list[float]:
    results: list[float] = []
    for step in steps:
        try:
            value = checked_step_value(step, tolerance)
        except RecursionError as error:
            raise ValueError(f"step '{step.label}': the expression is nested too deeply") from error
        except ValueError as error:
            raise ValueError(f"step '{step.label}': {error}") from error
        if value is not None:
            results.append(value)
    return results


def expression_numbers(steps: list[CalcStep]) -> list[float]:
    return [
        float(token)
        for step in steps
        for token in tokenize(step.expression)
        if NUMBER.fullmatch(token)
    ]


def close_to_any(value: float, candidates: list[float], tolerance: float) -> bool:
    return any(abs(value - candidate) <= tolerance for candidate in candidates)
