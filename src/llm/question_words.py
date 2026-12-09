import re

from rapidfuzz import fuzz

from src.config import Settings
from src.ingest.courses import (
    COURSE_CODE_PATTERN,
    Course,
    alias_map,
    compact_code,
    match_course_code,
)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.\d+)?")
POSSESSIVE_PATTERN = re.compile(r"['’]s\b")
TRAILING_DIGITS = re.compile(r"\d+$")


def question_tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(POSSESSIVE_PATTERN.sub("", text.lower()))


def phrase_at(tokens: list[str], phrase: list[str]) -> int | None:
    for start in range(len(tokens) - len(phrase) + 1):
        if tokens[start : start + len(phrase)] == phrase:
            return start
    return None


def phrase_end(tokens: list[str], phrases: list[str]) -> int | None:
    ends = []
    for phrase in phrases:
        words = question_tokens(phrase)
        start = phrase_at(tokens, words) if words else None
        if start is not None:
            ends.append(start + len(words))
    return min(ends) if ends else None


def has_any_phrase(tokens: list[str], phrases: list[str]) -> bool:
    return phrase_end(tokens, phrases) is not None


def is_marks_token(token: str, settings: Settings) -> bool:
    base = TRAILING_DIGITS.sub("", token) or token
    words = [word for phrase in settings.question_words.marks for word in question_tokens(phrase)]
    if base in words or base.removesuffix("s") in words:
        return True
    minimum = settings.question_words.fuzzy_min_length
    if len(base) < minimum:
        return False
    near = [word for word in words if len(word) >= minimum]
    threshold = settings.question_words.word_fuzzy_min
    return any(fuzz.ratio(base, word) >= threshold for word in near)


def has_marks_word(tokens: list[str], settings: Settings) -> bool:
    if has_any_phrase(tokens, settings.question_words.marks):
        return True
    return any(is_marks_token(token, settings) for token in tokens)


def has_personal_marker(tokens: list[str], settings: Settings) -> bool:
    return any(token in settings.question_words.personal for token in tokens)


def with_config_aliases(courses: list[Course], settings: Settings) -> list[Course]:
    extra: dict[str, list[str]] = {}
    codes = {course.code for course in courses}
    for alias, code in settings.question_words.course_aliases.items():
        if code in codes:
            extra.setdefault(code, []).append(alias)
    merged = []
    for course in courses:
        known = {alias.lower() for alias in course.aliases}
        added = [alias for alias in extra.get(course.code, []) if alias.lower() not in known]
        merged.append(course.model_copy(update={"aliases": [*course.aliases, *added]}))
    return merged


def named_course_codes(question: str, courses: list[Course], settings: Settings) -> list[str]:
    tokens = question_tokens(question)
    taken = [False] * len(tokens)
    found: dict[int, str] = {}
    phrases = {tuple(question_tokens(alias)): code for alias, code in alias_map(courses).items()}
    codes = {course.code for course in courses}
    for index, token in enumerate(tokens):
        if compact_code(token).upper() in codes:
            found[index] = compact_code(token).upper()
            taken[index] = True
    for phrase, code in sorted(phrases.items(), key=lambda item: -len(item[0])):
        start = phrase_at(tokens, list(phrase)) if phrase else None
        if start is None or any(taken[start : start + len(phrase)]):
            continue
        found[start] = code
        taken[start : start + len(phrase)] = [True] * len(phrase)
    return list(dict.fromkeys(found[index] for index in sorted(found)))


def names_a_course(question: str, courses: list[Course], settings: Settings) -> bool:
    return bool(named_course_codes(question, courses, settings))


def keeps_data_intents(
    question: str, courses: list[Course], settings: Settings, hinted: bool = False
) -> bool:
    tokens = question_tokens(question)
    personal_marks = has_personal_marker(tokens, settings) and has_marks_word(tokens, settings)
    return hinted or personal_marks or names_a_course(question, courses, settings)


def pronoun_asks_for_marks(tokens: list[str], settings: Settings) -> bool:
    pronouns = {
        word
        for phrase in settings.question_words.relational_pronouns
        for word in question_tokens(phrase)
    }
    return any(
        token in pronouns and has_marks_word(tokens[index + 1 : index + 2], settings)
        for index, token in enumerate(tokens)
    )


def has_relational_phrase(question: str, settings: Settings) -> bool:
    tokens = question_tokens(question)
    return has_any_phrase(tokens, settings.question_words.relational) or pronoun_asks_for_marks(
        tokens, settings
    )


def asks_all_courses(question: str, settings: Settings) -> bool:
    return has_any_phrase(question_tokens(question), settings.question_words.all_courses)


def is_not_a_person(mention: str, courses: list[Course], settings: Settings) -> bool:
    tokens = question_tokens(mention)
    if not tokens:
        return True
    if all(
        is_marks_token(token, settings) or has_personal_marker([token], settings)
        for token in tokens
    ):
        return True
    if re.match(COURSE_CODE_PATTERN, compact_code(mention)):
        return True
    return match_course_code(mention, courses, settings, fuzzy_codes=True) is not None
