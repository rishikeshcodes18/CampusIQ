import json
from pathlib import Path
from typing import Any

import pytest

from src.config import Settings, load_settings
from src.ingest.courses import Course, load_courses
from src.llm.client import ChatMessage
from src.llm.prompts import ASK_COURSE, CANT_ANSWER
from src.llm.router import Route, route_question

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = Path(__file__).resolve().parent / "fixtures" / "courses.json"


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


@pytest.fixture
def courses() -> list[Course]:
    return load_courses(FIXTURE_COURSES_PATH)


def router_json(
    intents: list[str],
    course: str | None = None,
    module_no: int | None = None,
    topic: str | None = None,
) -> str:
    return json.dumps(
        {"intents": intents, "course": course, "module_no": module_no, "topic": topic}
    )


def run(
    question: str, replies: list[str], courses: list[Course], settings: Settings
) -> tuple[Route, ScriptedClient]:
    client = ScriptedClient(replies)
    return route_question(question, client, courses, settings), client


LABELLED_QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions_router.json"
LABELLED_QUESTIONS: list[dict[str, Any]] = json.loads(
    LABELLED_QUESTIONS_PATH.read_text(encoding="utf-8")
)


def test_labelled_set_has_ten_questions_covering_every_intent() -> None:
    assert len(LABELLED_QUESTIONS) == 10
    covered = {intent for item in LABELLED_QUESTIONS for intent in item["intents"]}
    assert covered == {
        "rules",
        "syllabus",
        "course_info",
        "calendar",
        "pyq",
        "marks",
        "grades",
        "out_of_scope",
    }


@pytest.mark.parametrize("item", LABELLED_QUESTIONS, ids=lambda item: item["question"])
def test_labelled_questions_route_correctly(
    item: dict[str, Any], courses: list[Course], settings: Settings
) -> None:
    question, intents, module_no = item["question"], item["intents"], item["module_no"]
    scripted = router_json(intents, item["course_mention"], module_no)
    route, client = run(question, [scripted], courses, settings)
    assert route.intents == intents
    assert route.course_code == item["course_code"]
    assert route.module_no == module_no
    assert route.needs_data is bool({"marks", "grades"} & set(intents))
    assert route.reply is None
    assert client.calls[0][-1].content == question


@pytest.mark.parametrize(
    "broken",
    [
        "not json",
        "{}",
        router_json([]),
        router_json(["weather"]),
        json.dumps({"intents": ["rules"], "course": None, "module_no": 0}),
        json.dumps({"intents": ["rules"], "extra": 1}),
        router_json(["out_of_scope", "rules"]),
    ],
)
def test_broken_reply_retries_once_then_cant_answer(
    broken: str, courses: list[Course], settings: Settings
) -> None:
    route, client = run("anything", [broken, broken], courses, settings)
    assert route.reply == CANT_ANSWER
    assert route.intents == []
    assert len(client.calls) == 2
    assert "rejected" in client.calls[1][-1].content


def test_broken_then_valid_reply_routes(courses: list[Course], settings: Settings) -> None:
    route, client = run("min attendance?", ["oops", router_json(["rules"])], courses, settings)
    assert route.intents == ["rules"]
    assert route.reply is None
    assert len(client.calls) == 2


def test_fuzzy_course_mention_asks_back(courses: list[Course], settings: Settings) -> None:
    route, _ = run("OS syllabus", [router_json(["syllabus"], "operating systm")], courses, settings)
    assert route.course_code == "BCSE303L"
    assert route.reply == ASK_COURSE.format(course_name="Operating Systems", course_code="BCSE303L")


def test_unknown_course_gives_no_code(courses: list[Course], settings: Settings) -> None:
    route, _ = run("Quantum syllabus", [router_json(["syllabus"], "quantum")], courses, settings)
    assert route.course_code is None
    assert route.reply is None


def test_topic_is_passed_through_and_blank_topic_is_none(
    courses: list[Course], settings: Settings
) -> None:
    with_topic = json.dumps({"intents": ["syllabus"], "course": None, "topic": " deadlock "})
    route, _ = run("What is deadlock?", [with_topic], courses, settings)
    assert route.topic == "deadlock"
    blank = json.dumps({"intents": ["syllabus"], "course": None, "topic": ""})
    route, _ = run("Syllabus?", [blank], courses, settings)
    assert route.topic is None
    route, _ = run("rules?", [router_json(["rules"])], courses, settings)
    assert route.topic is None


def test_duplicate_intents_are_collapsed(courses: list[Course], settings: Settings) -> None:
    route, _ = run(
        "Will I pass my marks in OS?", [router_json(["rules", "rules", "marks"])], courses, settings
    )
    assert route.intents == ["rules", "marks"]


@pytest.mark.parametrize("null_word", ["null", "None", "NULL"])
def test_null_word_course_is_no_course(
    null_word: str, courses: list[Course], settings: Settings
) -> None:
    reply = json.dumps({"intents": ["rules"], "course": null_word, "exam": null_word})
    route, _ = run("What is the minimum mark to pass?", [reply], courses, settings)
    assert route.course_code is None
    assert route.exam_name is None
    assert route.reply is None


def test_named_student_drops_class_marks(courses: list[Course], settings: Settings) -> None:
    reply = json.dumps(
        {"intents": ["class_marks", "marks"], "course": "BCSE303L", "student_id": "2099CSE9999"}
    )
    route, _ = run("Marks of 2099CSE9999 in BCSE303L", [reply], courses, settings)
    assert route.intents == ["marks"]
    assert route.needs_data


def test_named_student_with_only_class_marks_becomes_marks(
    courses: list[Course], settings: Settings
) -> None:
    reply = json.dumps({"intents": ["class_marks"], "course": "BCSE303L", "student_id": "S9"})
    route, _ = run("CAT1 of S9 in BCSE303L", [reply], courses, settings)
    assert route.intents == ["marks"]


def test_class_marks_without_student_id_is_kept(courses: list[Course], settings: Settings) -> None:
    reply = json.dumps({"intents": ["class_marks"], "course": "BCSE303L", "exam": "CAT1"})
    route, _ = run("Class average of CAT1 in BCSE303L", [reply], courses, settings)
    assert route.intents == ["class_marks"]


def test_syllabus_with_a_course_and_no_topic_becomes_course_info(
    courses: list[Course], settings: Settings
) -> None:
    route, _ = run("syllabus of OS", [router_json(["syllabus"], "OS")], courses, settings)
    assert route.intents == ["course_info"]


def test_syllabus_with_a_topic_stays_syllabus(courses: list[Course], settings: Settings) -> None:
    scripted = router_json(["syllabus"], "OS", topic="deadlock")
    route, _ = run("what is deadlock in OS", [scripted], courses, settings)
    assert route.intents == ["syllabus"]


def test_syllabus_without_course_or_topic_stays_syllabus(
    courses: list[Course], settings: Settings
) -> None:
    route, _ = run("what is deadlock", [router_json(["syllabus"])], courses, settings)
    assert route.intents == ["syllabus"]
