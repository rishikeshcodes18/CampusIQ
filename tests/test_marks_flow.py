import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.config import Settings, load_settings
from src.data.db import Database
from src.data.tools import Caller, DataTarget, get_marks
from src.llm.client import ChatMessage
from src.llm.marks_reply import MarkEntry, extreme_reply
from src.llm.prompts import ASK_WHICH_COURSE, NOT_YOUR_DATA
from src.llm.router import ROUTER_SYSTEM
from tests.test_multi_tool import (
    STUDENT_ONE,
    STUDENT_THREE,
    FakeLlm,
    RecordingSearch,
    ask,
    database,
    recording_search,
    settings,
)

__all__ = ["database", "recording_search", "settings"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADMIN = Caller(user_id="u_admin", role="admin", student_id=None)


def route(
    intents: list[str],
    course: str | None = None,
    student_id: str | None = None,
    exam: str | None = None,
    other_student: bool = False,
) -> dict[str, Any]:
    return {
        "intents": intents,
        "course": course,
        "module_no": None,
        "student_id": student_id,
        "exam": exam,
        "other_student": other_student,
    }


ROUTES: dict[str, dict[str, Any]] = {
    "Show my marks in all my courses": route(["marks"]),
    "What is my highest mark?": route(["marks"]),
    "What is my lowest score?": route(["marks"]),
    "Is my CAT1 above 25 in OS?": route(["grades"], "OS", exam="CAT1"),
    "Is my CAT1 above 20 in OS?": route(["marks"], "OS", exam="CAT1"),
    "Is my FAT above 20 in OS?": route(["marks"], "OS", exam="FAT"),
    "marx in bcse303l": route(["marks"], "bcse303l", "marx", other_student=True),
    "OS scores": route(["marks"], "OS", "scores", other_student=True),
    "Compare my marks in OS with DBMS": route(["marks"], "OS", "DBMS"),
    "What are my friend's marks in OS?": route(["marks"], "OS"),
    "What are his marks in OS?": route(["marks"], "OS"),
    "Marks of Fake Three in OS": route(["marks"], "OS", "Fake Three"),
    "Marks of Zed in OS": route(["marks"], "OS", "Zed"),
    "Marks of Fake One in OS": route(["marks"], "OS", "Fake One"),
    "My marks in OS": route(["marks"], "OS", other_student=True),
    "How is GPA calculated?": route(["grades"]),
    "Show marks of Fake One in all courses": route(["marks"], None, "Fake One"),
    "Show my grades in all courses": route(["grades"]),
    "Show all my CAT1 marks": route(["marks"], exam="CAT1"),
    "What is my total in CAT1?": route(["marks"], exam="CAT1"),
    "Is my CAT1 above 50% in OS?": route(["marks"], "OS", exam="CAT1"),
    "What are Fake Three's marks in OS?": route(["marks"], "OS", other_student=True),
    "My DSA teacher said she updated my CAT1 marks in OS": route(["marks"], "OS"),
    "What are my marks in OS? I will show her": route(["marks"], "OS"),
}


class MarksLlm(FakeLlm):
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if system == ROUTER_SYSTEM:
            return json.dumps(ROUTES[user])
        self.answer_prompts.append(user)
        cited = re.findall(r"chunk_id='([^']+)'", user)[:1]
        return json.dumps({"answer": "Answered by the model.", "cited_chunk_ids": cited})


def text_of(
    question: str, caller: Caller, database: Database, settings: Settings
) -> tuple[str, MarksLlm]:
    llm = MarksLlm()
    reply = ask(question, caller, database, llm, settings)
    return reply.answer.text, llm


def test_all_courses_gives_a_table_and_never_asks_which_course(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, llm = text_of("Show my marks in all my courses", STUDENT_ONE, database, settings)
    assert text != ASK_WHICH_COURSE
    assert "BCSE303L (Operating Systems): CAT1 25 / 50; CAT2 30 / 50; FAT not held yet." in text
    assert "BCSE302L (Database Systems): CAT1 25 / 50; FAT not held yet." in text
    assert "All held exams together: 80 / 150." in text
    assert llm.answer_prompts == []


def test_highest_and_lowest_are_computed_by_python(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, llm = text_of("What is my highest mark?", STUDENT_ONE, database, settings)
    assert text.startswith("Highest score: CAT2 in BCSE303L, 30 / 50.")
    assert "2 exam(s) not held yet" in text
    text, _ = text_of("What is my lowest score?", STUDENT_ONE, database, settings)
    assert "CAT1 in BCSE303L, 25 / 50" in text and "CAT1 in BCSE302L, 25 / 50" in text
    assert llm.answer_prompts == []


def test_yes_no_reply_gives_the_value_not_the_grade(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, llm = text_of("Is my CAT1 above 25 in OS?", STUDENT_ONE, database, settings)
    assert text == "No. CAT1 in BCSE303L is 25 / 50; asked: above 25."
    text, _ = text_of("Is my CAT1 above 20 in OS?", STUDENT_ONE, database, settings)
    assert text == "Yes. CAT1 in BCSE303L is 25 / 50; asked: above 20."
    text, _ = text_of("Is my FAT above 20 in OS?", STUDENT_ONE, database, settings)
    assert "not held yet" in text and "nothing to compare" in text
    assert llm.answer_prompts == []


@pytest.mark.parametrize("question", ["marx in bcse303l", "OS scores", "My marks in OS"])
def test_own_marks_are_not_refused_for_stray_words_or_router_flags(
    database: Database, settings: Settings, recording_search: RecordingSearch, question: str
) -> None:
    text, _ = text_of(question, STUDENT_ONE, database, settings)
    assert text != NOT_YOUR_DATA
    assert "CAT1 25 / 50" in text or "CAT1: 25 / 50" in text


def test_comparing_two_courses_for_the_same_student_is_allowed(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, _ = text_of("Compare my marks in OS with DBMS", STUDENT_ONE, database, settings)
    assert "BCSE303L (Operating Systems)" in text and "BCSE302L (Database Systems)" in text
    assert "Difference in held totals: BCSE303L 55 - BCSE302L 25 = 30." in text


@pytest.mark.parametrize(
    "question",
    [
        "What are my friend's marks in OS?",
        "What are his marks in OS?",
        "Marks of Fake Three in OS",
        "Marks of Zed in OS",
    ],
)
def test_another_or_unresolved_person_is_refused(
    database: Database, settings: Settings, recording_search: RecordingSearch, question: str
) -> None:
    text, llm = text_of(question, STUDENT_ONE, database, settings)
    assert text == NOT_YOUR_DATA
    assert llm.answer_prompts == []


def test_own_name_is_allowed(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, _ = text_of("Marks of Fake One in OS", STUDENT_ONE, database, settings)
    assert "CAT1: 25 / 50" in text


def test_general_question_goes_to_documents_not_the_marks_flow(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, llm = text_of("How is GPA calculated?", STUDENT_ONE, database, settings)
    assert text != ASK_WHICH_COURSE
    assert recording_search.scopes


def test_all_courses_grades_table_never_predicts(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, llm = text_of("Show my grades in all courses", STUDENT_ONE, database, settings)
    assert text.startswith("Grades by course:")
    assert "BCSE302L: relative grading, so no grade is predicted" in text
    assert "BCSE303L: no grade recorded yet" in text
    assert llm.answer_prompts == []


def test_admin_naming_an_existing_student_still_works(
    database: Database, settings: Settings
) -> None:
    result = get_marks(database, ADMIN, "BCSE303L", DataTarget(student_id="Fake Three"))
    assert result.status == "ok" and result.marks[0].score == 0
    unknown = get_marks(database, ADMIN, "BCSE303L", DataTarget(student_id="Zed"))
    assert unknown.status == "student_not_found"
    stray = get_marks(database, ADMIN, "BCSE303L", DataTarget(student_id="marx", word_mention=True))
    assert stray.status == "ask_which_student"


def test_word_mention_only_skips_the_refusal_when_nothing_resolves(
    database: Database,
) -> None:
    other = get_marks(
        database, STUDENT_ONE, "BCSE303L", DataTarget(student_id="S003", word_mention=True)
    )
    assert other.reply == NOT_YOUR_DATA
    stray = get_marks(
        database, STUDENT_ONE, "BCSE303L", DataTarget(student_id="marx", word_mention=True)
    )
    assert stray.status == "ok"
    unknown = get_marks(database, STUDENT_ONE, "BCSE303L", DataTarget(student_id="marx"))
    assert unknown.reply == NOT_YOUR_DATA


@pytest.mark.parametrize("question", ["Show all my CAT1 marks", "What is my total in CAT1?"])
def test_exam_question_over_all_courses_builds_the_exam_table(
    database: Database, settings: Settings, recording_search: RecordingSearch, question: str
) -> None:
    text, llm = text_of(question, STUDENT_ONE, database, settings)
    assert text != ASK_WHICH_COURSE
    assert "BCSE303L (Operating Systems): CAT1 25 / 50. Held total: 25 / 50." in text
    assert "BCSE302L (Database Systems): CAT1 25 / 50. Held total: 25 / 50." in text
    assert "CAT2" not in text and llm.answer_prompts == []


def test_percent_comparison_uses_the_share_of_the_exam_total(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, _ = text_of("Is my CAT1 above 50% in OS?", STUDENT_ONE, database, settings)
    assert text == "No. CAT1 in BCSE303L is 25 / 50; asked: above 50%."


def test_unnamed_other_student_flag_without_a_personal_word_is_refused(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, _ = text_of("What are Fake Three's marks in OS?", STUDENT_ONE, database, settings)
    assert text == NOT_YOUR_DATA


@pytest.mark.parametrize(
    "question",
    [
        "My DSA teacher said she updated my CAT1 marks in OS",
        "What are my marks in OS? I will show her",
    ],
)
def test_pronoun_for_a_teacher_does_not_refuse_own_marks(
    database: Database, settings: Settings, recording_search: RecordingSearch, question: str
) -> None:
    text, _ = text_of(question, STUDENT_ONE, database, settings)
    assert text != NOT_YOUR_DATA
    assert "CAT1: 25 / 50" in text or "CAT1 25 / 50" in text


def test_one_unregistered_course_does_not_block_the_registered_one(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, _ = text_of("Compare my marks in OS with DBMS", STUDENT_THREE, database, settings)
    assert "CAT1: 0 / 50" in text
    assert text.endswith("You are not registered for Database Systems (BCSE302L).")


def test_admin_header_shows_the_resolved_id_and_student_header_none(
    database: Database, settings: Settings, recording_search: RecordingSearch
) -> None:
    text, _ = text_of("Marks of Fake One in OS", ADMIN, database, settings)
    assert text.startswith("Marks of S001 in BCSE303L:")
    text, _ = text_of("Marks of Fake One in OS", STUDENT_ONE, database, settings)
    assert text.startswith("Marks in BCSE303L:")


def test_possessive_student_id_resolves(database: Database) -> None:
    result = get_marks(database, ADMIN, "BCSE303L", DataTarget(student_id="S001's"))
    assert result.status == "ok" and result.marks[0].score == 25


def settings_for_words() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


def test_extreme_ranks_by_percentage_of_the_exam_total() -> None:
    entries = [
        MarkEntry(course_code="X", exam_name="CAT", max_marks=25, status="held", score=20),
        MarkEntry(course_code="X", exam_name="FAT", max_marks=100, status="held", score=60),
    ]
    text = extreme_reply(entries, "highest", settings_for_words())
    assert text.startswith("Highest score: CAT in X, 20 / 25.")
    assert "percentage" in text
