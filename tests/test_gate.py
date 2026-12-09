import json
from pathlib import Path
from typing import Any

import pytest

from src.config import Settings, load_settings
from src.ingest.courses import Course, load_courses
from src.llm.question_words import (
    asks_all_courses,
    has_relational_phrase,
    is_marks_token,
    is_not_a_person,
    keeps_data_intents,
    named_course_codes,
    question_tokens,
    with_config_aliases,
)
from src.llm.reply_type import Comparison, find_comparison, pick_reply_type
from src.llm.router import ROUTER_SYSTEM, route_question
from tests.test_router import ScriptedClient, router_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
GATE_QUESTIONS: list[dict[str, str]] = json.loads(
    (FIXTURES / "gate_questions.json").read_text(encoding="utf-8")
)


@pytest.fixture
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


@pytest.fixture
def courses(settings: Settings) -> list[Course]:
    return with_config_aliases(load_courses(FIXTURES / "courses.json"), settings)


def course(code: str, name: str, aliases: list[str]) -> Course:
    return Course(
        code=code,
        name=name,
        aliases=aliases,
        credits=3,
        grading_type="relative",
        course_type="theory",
    )


def test_gate_set_has_fifty_questions_half_and_half() -> None:
    labels = [item["label"] for item in GATE_QUESTIONS]
    assert len(labels) == 50
    assert labels.count("rag") == 25 and labels.count("marks") == 25


@pytest.mark.parametrize("item", GATE_QUESTIONS, ids=lambda item: item["question"])
def test_gate_alone_matches_labels(
    item: dict[str, str], courses: list[Course], settings: Settings
) -> None:
    kept = keeps_data_intents(item["question"], courses, settings)
    assert kept == (item["label"] == "marks")


def test_typo_of_a_marks_word_counts_as_a_marks_word(settings: Settings) -> None:
    assert is_marks_token("marx", settings)
    assert is_marks_token("scors", settings)
    assert is_marks_token("cat1", settings)
    assert not is_marks_token("hostel", settings)
    assert not is_marks_token("me", settings)


def test_config_aliases_resolve_to_codes_present_in_the_course_list(settings: Settings) -> None:
    listed = [
        course("BCSE202L", "Data Structures and Algorithms", []),
        course("BCSE308L", "Computer Networks", []),
        course("BCSE302L", "Database Systems", []),
        course("BCSE303L", "Operating Systems", []),
    ]
    merged = with_config_aliases(listed, settings)
    assert named_course_codes("my dsa marks", merged, settings) == ["BCSE202L"]
    assert named_course_codes("cn and os", merged, settings) == ["BCSE308L", "BCSE303L"]
    assert named_course_codes("dbms scores", merged, settings) == ["BCSE302L"]


def test_course_named_by_code_name_or_alias(courses: list[Course], settings: Settings) -> None:
    assert named_course_codes("marx in bcse303l", courses, settings) == ["BCSE303L"]
    assert named_course_codes("Operating Systems lab", courses, settings) == ["BCSE303P"]
    assert named_course_codes("compare OS with DBMS", courses, settings) == [
        "BCSE303L",
        "BCSE302L",
    ]
    assert named_course_codes("what is a deadlock", courses, settings) == []


def test_gate_keeps_personal_marks_and_course_questions(
    courses: list[Course], settings: Settings
) -> None:
    assert keeps_data_intents("what are my marks", courses, settings)
    assert keeps_data_intents("scores of bcse303l", courses, settings)
    assert not keeps_data_intents("what are marks", courses, settings)
    assert not keeps_data_intents("can I see my answer script", courses, settings)


def test_relational_phrases_come_from_config(settings: Settings) -> None:
    assert has_relational_phrase("what are my friend's marks", settings)
    assert has_relational_phrase("marks of my roommate", settings)
    assert has_relational_phrase("what did she score", settings)
    assert not has_relational_phrase("what are my marks in OS", settings)
    assert not has_relational_phrase("what is this", settings)


def test_words_that_are_not_people(courses: list[Course], settings: Settings) -> None:
    assert is_not_a_person("marx", courses, settings)
    assert is_not_a_person("scores", courses, settings)
    assert is_not_a_person("bcse308l", courses, settings)
    assert is_not_a_person("DBMS", courses, settings)
    assert not is_not_a_person("Fake Three", courses, settings)
    assert not is_not_a_person("S003", courses, settings)


def test_all_courses_words(settings: Settings) -> None:
    assert asks_all_courses("show all my marks", settings)
    assert asks_all_courses("in which course is my score highest", settings)
    assert asks_all_courses("what is my total", settings)
    assert not asks_all_courses("my marks in os", settings)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("is my CAT1 above 25", "yes_no"),
        ("is my cat 1 at least 20 in os", "yes_no"),
        ("what is my highest score", "max"),
        ("lowest mark in os", "max"),
        ("what grade did I get", "grade"),
        ("what are my marks", "mark"),
    ],
)
def test_reply_type_comes_from_the_question(
    question: str, expected: str, settings: Settings
) -> None:
    assert pick_reply_type(question, settings) == expected


def test_comparison_takes_the_number_after_the_comparison_word(settings: Settings) -> None:
    found = find_comparison("is my CAT 1 above 25", settings)
    assert found == Comparison(direction="above", threshold=25.0)
    assert find_comparison("is my CAT1 below 12.5", settings) == Comparison(
        direction="below", threshold=12.5
    )
    assert find_comparison("is my CAT1 above average", settings) is None


def test_tokens_drop_possessives() -> None:
    assert question_tokens("My friend's Marks, CAT1!") == ["my", "friend", "marks", "cat1"]


def test_router_demotes_general_questions_to_rules(
    courses: list[Course], settings: Settings
) -> None:
    client = ScriptedClient([router_json(["grades"])])
    route = route_question("How is GPA calculated?", client, courses, settings)
    assert route.intents == ["rules"] and not route.needs_data
    client = ScriptedClient([router_json(["marks", "class_marks"])])
    route = route_question("Can I see my answer script?", client, courses, settings)
    assert route.intents == ["rules"]


def test_router_gate_never_promotes(courses: list[Course], settings: Settings) -> None:
    client = ScriptedClient([router_json(["rules"])])
    route = route_question("What are my marks in OS?", client, courses, settings)
    assert route.intents == ["rules"]


def test_router_prompt_has_negative_examples() -> None:
    for example in ("How is GPA calculated?", "Can I see my answer script?", "What is an N grade?"):
        assert example in ROUTER_SYSTEM


def test_router_route_fields_for_data_questions(courses: list[Course], settings: Settings) -> None:
    reply: dict[str, Any] = {"intents": ["marks"], "course": None, "student_id": "marx"}
    client = ScriptedClient([json.dumps(reply)])
    route = route_question("show all my marks", client, courses, settings)
    assert route.all_courses and route.course_code is None
    client = ScriptedClient([json.dumps(reply | {"intents": ["grades"], "exam": "CAT1"})])
    route = route_question("is my CAT1 above 25 in OS", client, courses, settings)
    assert route.intents == ["marks"] and route.reply_type == "yes_no"
    assert route.course_code == "BCSE303L" and route.word_mention


def routed(question: str, reply: dict[str, Any], courses: list[Course], settings: Settings) -> Any:
    return route_question(question, ScriptedClient([json.dumps(reply)]), courses, settings)


def test_gate_keeps_total_and_plural_exam_words(courses: list[Course], settings: Settings) -> None:
    assert keeps_data_intents("What is my total in operating sys?", courses, settings)
    assert keeps_data_intents("What did I get in my CATs?", courses, settings)


def test_gate_keeps_data_when_the_router_found_a_course_or_a_person(
    courses: list[Course], settings: Settings
) -> None:
    base: dict[str, Any] = {"intents": ["marks"]}
    spaced = routed("Marks of S003 in BCSE 303L", base | {"course": "BCSE303L"}, courses, settings)
    assert spaced.intents == ["marks"] and spaced.course_code == "BCSE303L"
    person = base | {"student_id": "S003", "exam": "CAT1"}
    kept = routed("What are the marks of S003 in CAT1?", person, courses, settings)
    assert kept.intents == ["marks"]
    named = base | {"student_id": "Fake One"}
    every = routed("Show marks of Fake One in all courses", named, courses, settings)
    assert every.intents == ["marks"] and every.all_courses


def test_gate_keeps_class_marks_when_router_set_exam_or_class(
    courses: list[Course], settings: Settings
) -> None:
    reply: dict[str, Any] = {"intents": ["class_marks"], "exam": "CAT1", "class_name": "CSE-A"}
    route = routed("class average of CAT1 for CSE-A", reply, courses, settings)
    assert route.intents == ["class_marks"]


def test_named_course_keeps_scope_off_all_courses(
    courses: list[Course], settings: Settings
) -> None:
    reply: dict[str, Any] = {"intents": ["marks"], "course": "BCSE303L"}
    route = routed("highest mark in BCSE 303L", reply, courses, settings)
    assert route.course_code == "BCSE303L" and not route.all_courses


def test_letter_grade_question_stays_grades(courses: list[Course], settings: Settings) -> None:
    reply: dict[str, Any] = {"intents": ["grades"], "course": "OS"}
    route = routed("Will I get an A in OS?", reply, courses, settings)
    assert route.intents == ["grades"]


def test_pronoun_counts_only_when_a_marks_word_follows(settings: Settings) -> None:
    assert has_relational_phrase("What are his marks in OS?", settings)
    assert has_relational_phrase("what is her CAT1", settings)
    assert not has_relational_phrase("My DSA teacher said she updated my CAT1 marks", settings)
    assert not has_relational_phrase("What are my marks? I will show her", settings)
    assert has_relational_phrase("what are my roommate's marks", settings)


def test_percent_comparison_and_max_marks_wording(settings: Settings) -> None:
    found = find_comparison("is my CAT1 above 50%", settings)
    assert found == Comparison(direction="above", threshold=50.0, percent=True)
    assert pick_reply_type("What is the max mark of CAT1 in OS?", settings) == "mark"
