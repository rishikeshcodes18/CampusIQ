import json
from pathlib import Path
from typing import Any

import pytest

from src.config import Settings, load_settings
from src.llm.client import ChatMessage
from src.llm.prompts import ASK_COURSE
from src.llm.rewrite import ChatHistory, Turn, confirmed_course, rewrite_question

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OS_QUESTION = "What are the modules in Operating Systems?"
OS_ANSWER = "Operating Systems has 7 modules, from process management to file systems."
DBMS_QUESTION = "What are the modules in Database Management Systems?"


class ScriptedClient:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[ChatMessage]] = []

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        self.calls.append(messages)
        return self.replies.pop(0)


@pytest.fixture
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


def settings_with_history(settings: Settings, history_turns: int) -> Settings:
    chat = settings.chat.model_copy(update={"history_turns": history_turns})
    return settings.model_copy(update={"chat": chat})


def os_turn() -> Turn:
    return Turn(question=OS_QUESTION, answer=OS_ANSWER)


def test_follow_up_becomes_full_dbms_question(settings: Settings) -> None:
    client = ScriptedClient([json.dumps({"stands_alone": False, "question": DBMS_QUESTION})])
    rewritten = rewrite_question("and for DBMS?", [os_turn()], client, settings)
    assert rewritten == DBMS_QUESTION
    prompt = client.calls[0][-1].content
    assert OS_QUESTION in prompt
    assert OS_ANSWER in prompt
    assert prompt.endswith("Latest message: and for DBMS?")


@pytest.mark.parametrize(
    "latest",
    [
        "bcse202l",
        "which module is it in?",
        "What about CAT2?",
        "and in OS?",
        "Explain module 4 too",
        "who teaches the course?",
        "no, I meant OS lab",
    ],
)
def test_short_or_referring_message_goes_to_the_llm(latest: str, settings: Settings) -> None:
    client = ScriptedClient([json.dumps({"stands_alone": False, "question": DBMS_QUESTION})])
    assert rewrite_question(latest, [os_turn()], client, settings) == DBMS_QUESTION


@pytest.mark.parametrize(
    "latest",
    [
        "what is the attendance criteria?",
        "will i pass in bacse202l exam",
        "i was caught with mobile phone in the exam. what will the college do to me now",
    ],
)
def test_standalone_message_skips_the_llm(latest: str, settings: Settings) -> None:
    client = ScriptedClient([])
    assert rewrite_question(latest, [os_turn()], client, settings) == latest
    assert client.calls == []


def test_llm_stands_alone_keeps_original_message(settings: Settings) -> None:
    merged = "What are the modules in DBMS, and what if I was caught with a phone?"
    client = ScriptedClient([json.dumps({"stands_alone": True, "question": merged})])
    assert rewrite_question("and for DBMS?", [os_turn()], client, settings) == "and for DBMS?"


def ask_course_turn() -> Turn:
    answer = ASK_COURSE.format(course_name="Data Structures and Algorithms", course_code="BCSE202L")
    return Turn(question="will i pass in bacse202l exam", answer=answer)


@pytest.mark.parametrize("reply", ["yes", "Yes!", "  ok ", "yeah."])
def test_yes_after_ask_course_confirms_the_code(reply: str) -> None:
    assert confirmed_course(reply, [os_turn(), ask_course_turn()]) == "BCSE202L"


@pytest.mark.parametrize(
    ("reply", "turns"),
    [
        ("yes", [os_turn()]),
        ("yes", []),
        ("no", [ask_course_turn()]),
        ("yes but for OS", [ask_course_turn()]),
        ("yes", [ask_course_turn(), os_turn()]),
    ],
)
def test_no_confirmation_without_yes_to_ask_course(reply: str, turns: list[Turn]) -> None:
    assert confirmed_course(reply, turns) is None


def test_no_history_skips_the_llm(settings: Settings) -> None:
    client = ScriptedClient([])
    assert rewrite_question("and for DBMS?", [], client, settings) == "and for DBMS?"
    assert client.calls == []


@pytest.mark.parametrize(
    "broken",
    [
        "not json",
        "{}",
        json.dumps({"stands_alone": False, "question": "  "}),
        json.dumps({"question": DBMS_QUESTION}),
        json.dumps({"q": "x"}),
    ],
)
def test_broken_reply_keeps_original_question(broken: str, settings: Settings) -> None:
    client = ScriptedClient([broken])
    assert rewrite_question("and for DBMS?", [os_turn()], client, settings) == "and for DBMS?"
    assert len(client.calls) == 1


def test_history_keeps_only_last_turns(settings: Settings) -> None:
    history = ChatHistory(settings_with_history(settings, 3))
    for number in range(5):
        history.add("student-a", f"question {number}", f"answer {number}")
    assert [turn.question for turn in history.recent("student-a")] == [
        "question 2",
        "question 3",
        "question 4",
    ]


def test_history_is_never_shared_between_users(settings: Settings) -> None:
    history = ChatHistory(settings)
    history.add("student-a", OS_QUESTION, OS_ANSWER)
    assert history.recent("student-b") == []
    assert history.recent("student-a") == [os_turn()]


def test_zero_history_turns_keeps_nothing(settings: Settings) -> None:
    history = ChatHistory(settings_with_history(settings, 0))
    history.add("student-a", OS_QUESTION, OS_ANSWER)
    assert history.recent("student-a") == []
