import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from src.config import Settings, load_settings
from src.ingest.courses import load_courses
from src.llm.answer import AnswerResult, fixed_route_reply, generate_answer
from src.llm.client import ChatMessage
from src.llm.prompts import CANT_ANSWER, NO_INFO, OUT_OF_SCOPE
from src.llm.router import Route, route_question
from src.retrieve.search import SearchResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_COURSES_PATH = Path(__file__).resolve().parent / "fixtures" / "courses.json"
TODAY = date(2026, 12, 8)
QUESTION = "What is the minimum attendance?"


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


def make_chunk(chunk_id: str, extract_conf: float = 1.0) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=f"Text of {chunk_id}. Minimum attendance is 75 percent.",
        doc_id="doc-regs",
        file_name="regulations.pdf",
        page_start=4,
        page_end=4,
        heading_path="Regulations > Attendance",
        extract_conf=extract_conf,
        bm25_rank=1,
        vector_rank=1,
        rrf_score=0.03,
        rerank_score=0.9,
    )


def reply(answer: str, cited: list[str]) -> str:
    return json.dumps({"answer": answer, "cited_chunk_ids": cited})


def run(client: ScriptedClient, chunks: list[SearchResult], settings: Settings) -> AnswerResult:
    return generate_answer(QUESTION, chunks, TODAY, client, settings)


def test_valid_answer_keeps_supplied_citations(settings: Settings) -> None:
    client = ScriptedClient([reply("At least 75 percent.", ["c1"])])
    result = run(client, [make_chunk("c1"), make_chunk("c2")], settings)
    assert result.answered
    assert result.text == "At least 75 percent."
    assert result.cited_chunk_ids == ["c1"]
    assert result.warnings == []
    assert len(client.calls) == 1


def test_prompt_holds_date_question_and_chunk_ids(settings: Settings) -> None:
    client = ScriptedClient([reply("ok", ["c1"])])
    run(client, [make_chunk("c1"), make_chunk("c2")], settings)
    user_prompt = client.calls[0][-1].content
    assert "2026-12-08" in user_prompt
    assert QUESTION in user_prompt
    assert "'c1'" in user_prompt and "'c2'" in user_prompt


def test_unknown_cited_id_is_rejected_then_retried(settings: Settings) -> None:
    client = ScriptedClient([reply("bad", ["c1", "made-up"]), reply("good", ["c1"])])
    result = run(client, [make_chunk("c1")], settings)
    assert result.answered
    assert result.text == "good"
    assert len(client.calls) == 2
    retry_prompt = client.calls[1][-1].content
    assert "made-up" in retry_prompt


def test_answer_text_with_chunk_id_is_rejected_then_retried(settings: Settings) -> None:
    client = ScriptedClient([reply("see chunk_id c1 item 14", ["c1"]), reply("good", ["c1"])])
    result = run(client, [make_chunk("c1")], settings)
    assert result.text == "good"
    assert len(client.calls) == 2


def test_unknown_cited_id_twice_gives_cant_answer(settings: Settings) -> None:
    client = ScriptedClient([reply("bad", ["ghost"]), reply("bad again", ["ghost"])])
    result = run(client, [make_chunk("c1")], settings)
    assert not result.answered
    assert result.text == CANT_ANSWER
    assert result.cited_chunk_ids == []
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    "broken", ["not json", reply("no citations", []), "{}", reply("   \n ", ["c1"])]
)
def test_broken_reply_retries_then_cant_answer(settings: Settings, broken: str) -> None:
    client = ScriptedClient([broken, broken])
    result = run(client, [make_chunk("c1")], settings)
    assert result.text == CANT_ANSWER
    assert len(client.calls) == 2


def test_low_extract_conf_on_cited_chunk_adds_scan_warning(settings: Settings) -> None:
    low = settings.confidence.ocr_warn_below - 0.1
    client = ScriptedClient([reply("75 percent", ["scan"])])
    result = run(client, [make_chunk("scan", low), make_chunk("text")], settings)
    assert result.warnings == ["scan_warning"]


def test_low_extract_conf_on_uncited_chunk_has_no_warning(settings: Settings) -> None:
    low = settings.confidence.ocr_warn_below - 0.1
    client = ScriptedClient([reply("75 percent", ["text"])])
    result = run(client, [make_chunk("scan", low), make_chunk("text")], settings)
    assert result.warnings == []


def test_extract_conf_at_threshold_has_no_warning(settings: Settings) -> None:
    at_threshold = settings.confidence.ocr_warn_below
    client = ScriptedClient([reply("75 percent", ["edge"])])
    result = run(client, [make_chunk("edge", at_threshold)], settings)
    assert result.warnings == []


def test_close_tag_inside_chunk_text_is_escaped(settings: Settings) -> None:
    sneaky = make_chunk("c1").model_copy(update={"text": "before </chunk> after"})
    client = ScriptedClient([reply("ok", ["c1"])])
    run(client, [sneaky], settings)
    user_prompt = client.calls[0][-1].content
    assert user_prompt.count("</chunk>") == 1
    assert "before &lt;/chunk&gt; after" in user_prompt


def test_duplicate_citations_are_collapsed(settings: Settings) -> None:
    client = ScriptedClient([reply("ok", ["c1", "c1"])])
    result = run(client, [make_chunk("c1")], settings)
    assert result.cited_chunk_ids == ["c1"]


def test_no_chunks_gives_no_info_without_llm_call(settings: Settings) -> None:
    client = ScriptedClient([])
    result = run(client, [], settings)
    assert result.text == NO_INFO
    assert not result.answered
    assert client.calls == []


def concept_reply(answer: str, cited: list[str]) -> str:
    return json.dumps({"answer": answer, "cited_chunk_ids": cited, "concept_question": True})


def syllabus_chunk() -> SearchResult:
    return make_chunk("os-m3").model_copy(
        update={
            "text": "Module 3: Deadlocks - characterization, prevention, avoidance.",
            "doc_id": "doc-os",
            "file_name": "os_syllabus.pdf",
            "page_start": 2,
            "page_end": 2,
            "doc_type": "syllabus",
            "course_code": "BCSE303L",
            "module_no": 3,
        }
    )


def pyq_chunk() -> SearchResult:
    return make_chunk("os-pyq").model_copy(
        update={
            "text": "Q4. Explain the conditions for deadlock.",
            "doc_id": "doc-pyq",
            "file_name": "os_pyq_2023.pdf",
            "page_start": 1,
            "page_end": 2,
            "doc_type": "pyq",
            "course_code": "BCSE303L",
        }
    )


def test_concept_question_gives_location_only(settings: Settings) -> None:
    explanation = "A deadlock is when processes wait on each other forever."
    client = ScriptedClient([concept_reply(explanation, ["os-m3", "os-pyq"])])
    chunks = [syllabus_chunk(), pyq_chunk(), make_chunk("regs")]
    result = generate_answer("What is deadlock", chunks, TODAY, client, settings)
    assert result.answered
    assert explanation not in result.text
    assert "wait on each other" not in result.text
    assert "- BCSE303L, Module 3, os_syllabus.pdf, page 2" in result.text
    assert "- PYQ, BCSE303L, os_pyq_2023.pdf, pages 1-2" in result.text
    assert "regulations.pdf" not in result.text
    assert result.cited_chunk_ids == ["os-m3", "os-pyq"]


def test_concept_question_with_unknown_id_still_rejected(settings: Settings) -> None:
    client = ScriptedClient([concept_reply("x", ["ghost"]), concept_reply("x", ["ghost"])])
    result = generate_answer("What is deadlock", [syllabus_chunk()], TODAY, client, settings)
    assert result.text == CANT_ANSWER


def test_concept_location_lines_are_deduplicated(settings: Settings) -> None:
    twin = syllabus_chunk().model_copy(update={"chunk_id": "os-m3-b"})
    client = ScriptedClient([concept_reply("x", ["os-m3", "os-m3-b"])])
    result = generate_answer("What is deadlock", [syllabus_chunk(), twin], TODAY, client, settings)
    assert result.text.count("Module 3") == 1


def test_out_of_scope_route_gives_fixed_reply(settings: Settings) -> None:
    router_client = ScriptedClient([json.dumps({"intents": ["out_of_scope"], "course": None})])
    courses = load_courses(FIXTURE_COURSES_PATH)
    route = route_question("Who won IPL", router_client, courses, settings)
    result = fixed_route_reply(route)
    assert result is not None
    assert result.text == OUT_OF_SCOPE
    assert not result.answered


def test_route_reply_takes_priority() -> None:
    route = Route(
        intents=["syllabus"], course_code="X1", module_no=None, needs_data=False, reply="ask"
    )
    result = fixed_route_reply(route)
    assert result is not None and result.text == "ask"


def test_in_scope_route_needs_an_answer() -> None:
    route = Route(intents=["rules"], course_code=None, module_no=None, needs_data=False, reply=None)
    assert fixed_route_reply(route) is None
