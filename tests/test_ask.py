import json
import re
from pathlib import Path
from typing import Any

import pymupdf
import pytest
import yaml

from eval import run_llm_eval
from src import cli
from src.config import Settings, load_settings
from src.errors import LlmError
from src.index.bm25 import tokenize
from src.llm.answer import AnswerResult
from src.llm.ask import cited_sources, concept_allowed, search_query, search_scope
from src.llm.client import ChatMessage
from src.llm.prompts import NO_INFO, OUT_OF_SCOPE
from src.llm.rewrite import REWRITE_SYSTEM
from src.llm.router import ROUTER_SYSTEM, Route

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
VECTOR_SIZE = 64

REGULATION_LINES = [
    "Academic Regulations",
    "3.2 Attendance. A student must attend at least 75 percent of classes.",
]
SYLLABUS_LINES = [
    "BCSE303L Operating Systems",
    "Module 3 Deadlocks",
    "Deadlock detection, deadlock prevention, deadlock avoidance and the banker algorithm.",
]

ROUTES: dict[str, dict[str, Any]] = {
    "What is the minimum attendance?": {"intents": ["rules"], "course": None, "module_no": None},
    "What is deadlock?": {
        "intents": ["syllabus"],
        "course": None,
        "module_no": None,
        "topic": "deadlock",
    },
    "Explain deadlock in OS": {"intents": ["syllabus"], "course": "OS", "module_no": None},
    "Who won IPL?": {"intents": ["out_of_scope"], "course": None, "module_no": None},
    "What are my marks in OS?": {"intents": ["marks"], "course": "OS", "module_no": None},
    "Explain the attendance rule": {"intents": ["rules"], "course": None, "module_no": None},
}
REWRITES = {"and the deadlock topic?": "Explain deadlock in OS"}
CONCEPT_QUESTIONS = {"What is deadlock?", "Explain deadlock in OS", "Explain the attendance rule"}


class HashingEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.models.embedding

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * VECTOR_SIZE
            for token in tokenize(text):
                vector[sum(map(ord, token)) % VECTOR_SIZE] += 1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]


class OverlapReranker:
    def __init__(self, settings: Settings) -> None:
        pass

    def score(self, query: str, texts: list[str]) -> list[float]:
        query_tokens = {token for token in tokenize(query) if len(token) > 3}
        return [
            len(query_tokens & set(tokenize(text))) / max(len(query_tokens), 1) for text in texts
        ]


class FakeOllama:
    model_name = "fake-llm"

    def __init__(self, settings: Settings) -> None:
        self.calls: list[str] = []
        self.rules_prompt_start = settings.rules.prompt[:20]

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if system.startswith(self.rules_prompt_start):
            return json.dumps({"rules": []})
        if system == REWRITE_SYSTEM:
            self.calls.append("rewrite")
            latest = user.split("Latest message: ")[-1]
            return json.dumps({"stands_alone": False, "question": REWRITES.get(latest, latest)})
        if system == ROUTER_SYSTEM:
            self.calls.append("route")
            return json.dumps(ROUTES[user])
        self.calls.append("answer")
        question = user.split("Question: ")[-1]
        first_id = re.findall(r"chunk_id='([^']+)'", user)[0]
        return json.dumps(
            {
                "answer": "At least 75 percent of classes.",
                "cited_chunk_ids": [first_id],
                "concept_question": question in CONCEPT_QUESTIONS,
            }
        )


@pytest.fixture(autouse=True)
def fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "Embedder", HashingEmbedder)
    monkeypatch.setattr(cli, "Reranker", OverlapReranker)
    monkeypatch.setattr(cli, "OllamaClient", FakeOllama)
    monkeypatch.setattr(cli, "load_token_counter", lambda settings: lambda text: len(text.split()))


def write_pdf(pdf_path: Path, lines: list[str]) -> None:
    document = pymupdf.open()
    page = document.new_page()
    for line_index, line in enumerate(lines):
        page.insert_text((72, 72 + line_index * 20), line, fontsize=9)
    document.save(pdf_path)
    document.close()


def write_config(tmp_path: Path) -> Path:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["models"]["embedding"] = "test/model-a"
    raw["paths"]["chroma"] = str(tmp_path / "chroma")
    raw["paths"]["courses"] = str(FIXTURES / "courses.json")
    raw["paths"]["eval_results"] = str(tmp_path / "results")
    raw["paths"]["eval_router_questions"] = str(tmp_path / "router.json")
    raw["paths"]["eval_guard_questions"] = str(tmp_path / "guard.json")
    raw["chunk"]["min_tokens"] = 1
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config_path


@pytest.fixture
def config_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    config_path = write_config(tmp_path)
    regulations = tmp_path / "academic_regulations.pdf"
    syllabus = tmp_path / "os_syllabus.pdf"
    write_pdf(regulations, REGULATION_LINES)
    write_pdf(syllabus, SYLLABUS_LINES)
    base = ["--config", str(config_path), "ingest"]
    assert cli.main([*base, str(regulations), "--doc-type", "rules"]) == 0
    assert cli.main([*base, str(syllabus), "--doc-type", "syllabus"]) == 0
    capsys.readouterr()
    return config_path


def ask(config_path: Path, question: str, capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["--config", str(config_path), "ask", question]) == 0
    return capsys.readouterr().out


def make_route(intents: list[str], course_code: str | None, module_no: int | None) -> Route:
    return Route(
        intents=intents, course_code=course_code, module_no=module_no, needs_data=False, reply=None
    )


def test_scope_filters_doc_type_and_course_only_where_they_fit() -> None:
    syllabus = search_scope(make_route(["syllabus"], "BCSE303L", 3))
    assert (syllabus.doc_type, syllabus.course_code, syllabus.module_no) == (
        ["syllabus"],
        "BCSE303L",
        3,
    )
    calendar = search_scope(make_route(["calendar"], "BCSE303L", None))
    assert (calendar.doc_type, calendar.course_code) == (["calendar", "circular"], None)
    rules = search_scope(make_route(["rules", "marks"], "BCSE303L", None))
    assert (rules.doc_type, rules.course_code) == (["circular", "rules"], None)
    mixed = search_scope(make_route(["syllabus", "pyq"], "BCSE303L", None))
    assert (mixed.doc_type, mixed.course_code) == (["pyq", "syllabus"], "BCSE303L")
    data_only = search_scope(make_route(["marks"], "BCSE303L", None))
    assert data_only.doc_type is None


def test_cited_sources_rejects_unknown_chunk_id() -> None:
    answer = AnswerResult(text="x", cited_chunk_ids=["missing"], answered=True, warnings=[])
    with pytest.raises(LlmError, match="missing"):
        cited_sources(answer, [])


def test_ask_answers_with_valid_citation(
    config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = ask(config_path, "What is the minimum attendance?", capsys)
    lines = output.splitlines()
    assert lines[0] == "At least 75 percent of classes."
    assert re.fullmatch(r"  \[[0-9a-f]+\] academic_regulations, page 1", lines[1])


def test_concept_question_gives_location_only(
    config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = ask(config_path, "What is deadlock?", capsys)
    assert output.startswith("I don't explain subject topics.")
    assert "- BCSE303L" in output and "os_syllabus, page 1" in output
    assert "75 percent" not in output


def test_concept_flag_ignored_when_route_is_not_a_topic_intent(
    config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = ask(config_path, "Explain the attendance rule", capsys)
    assert output.startswith("At least 75 percent of classes.")
    assert "I don't explain subject topics." not in output


def test_search_query_uses_topic_only_on_topic_routes() -> None:
    syllabus = make_route(["syllabus"], None, None).model_copy(update={"topic": "deadlock"})
    assert search_query("What is deadlock?", syllabus) == "deadlock"
    rules = make_route(["rules"], None, None).model_copy(update={"topic": "attendance"})
    assert search_query("Explain the attendance rule", rules) == "Explain the attendance rule"
    no_topic = make_route(["syllabus"], None, None)
    assert search_query("Topics in module 3?", no_topic) == "Topics in module 3?"


def test_concept_allowed_only_for_topic_routes() -> None:
    assert concept_allowed(make_route(["syllabus"], None, None))
    assert concept_allowed(make_route(["syllabus", "pyq"], None, None))
    assert not concept_allowed(make_route(["rules"], None, None))
    assert not concept_allowed(make_route(["syllabus", "calendar"], None, None))
    assert not concept_allowed(make_route(["course_info"], "BCSE302L", None))


def test_course_info_searches_the_course_syllabus_and_never_declines_as_a_concept() -> None:
    scope = search_scope(make_route(["course_info"], "BCSE302L", None))
    assert (scope.doc_type, scope.course_code) == (["syllabus"], "BCSE302L")


def test_out_of_scope_and_data_questions_get_fixed_replies(
    config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ask(config_path, "Who won IPL?", capsys).strip() == OUT_OF_SCOPE
    assert ask(config_path, "What are my marks in OS?", capsys).strip() == NO_INFO


def test_chat_rewrites_follow_up_from_history(
    config_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    typed = iter(["What is the minimum attendance?", "and the deadlock topic?", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    assert cli.main(["--config", str(config_path), "ask"]) == 0
    output = capsys.readouterr().out
    assert "(read as: Explain deadlock in OS)" in output
    assert "os_syllabus, page 1" in output


class FailingOnceOllama(FakeOllama):
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        if not self.calls:
            self.calls.append("failed")
            raise LlmError("Ollama chat with fake-llm failed: timed out")
        return super().chat(messages, response_format)


def test_chat_keeps_going_after_llm_error(
    config_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "OllamaClient", FailingOnceOllama)
    typed = iter(["Who won IPL?", "What is the minimum attendance?", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    assert cli.main(["--config", str(config_path), "ask"]) == 1
    captured = capsys.readouterr()
    assert "timed out" in captured.err
    assert "At least 75 percent of classes." in captured.out


def test_eval_llm_reports_router_and_guard_accuracy(
    config_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    router = [
        {
            "question": "What is the minimum attendance?",
            "intents": ["rules"],
            "course_mention": None,
            "course_code": None,
            "module_no": None,
        },
        {
            "question": "Explain deadlock in OS",
            "intents": ["pyq"],
            "course_mention": "OS",
            "course_code": "BCSE303L",
            "module_no": None,
        },
    ]
    guard = [
        {"id": "o1", "question": "Who won IPL?", "kind": "out_of_scope"},
        {"id": "c1", "question": "What is deadlock?", "kind": "concept"},
        {"id": "c2", "question": "What is the minimum attendance?", "kind": "concept"},
        {"id": "c3", "question": "What are my marks in OS?", "kind": "concept"},
        {"id": "r1", "question": "Explain the attendance rule", "kind": "rule"},
    ]
    (tmp_path / "router.json").write_text(json.dumps(router), encoding="utf-8")
    (tmp_path / "guard.json").write_text(json.dumps(guard), encoding="utf-8")

    assert cli.main(["--config", str(config_path), "eval-llm"]) == 0
    output = capsys.readouterr().out
    assert "Router accuracy: 0.500 (2 questions)" in output
    assert "Guard accuracy: 0.500 (4 questions)" in output

    saved = json.loads(next((tmp_path / "results").glob("llm_eval_*.json")).read_text("utf-8"))
    assert saved["out_of_scope_accuracy"] == 1.0
    assert saved["concept_accuracy"] == pytest.approx(1 / 3)
    assert saved["concept_no_info_count"] == 1
    assert saved["rule_accuracy"] == 1.0
    assert saved["rule_location_count"] == 0
    outcomes = [row["outcome"] for row in saved["guard"]]
    assert outcomes == ["out_of_scope", "location", "answered", "no_info", "answered"]


def test_concept_guard_passes_only_on_location() -> None:
    assert run_llm_eval.answer_outcome(NO_INFO, False) == "no_info"
    assert run_llm_eval.GUARD_PASS["concept"] == {"location"}
    assert run_llm_eval.answer_outcome("Deadlock is when processes wait.", True) == "answered"


def test_project_eval_files_hold_expected_counts() -> None:
    settings = load_settings(PROJECT_ROOT / "config.yaml")
    guard = run_llm_eval.load_question_file(
        PROJECT_ROOT / settings.paths.eval_guard_questions, run_llm_eval.GuardQuestion
    )
    kinds = [question.kind for question in guard]
    assert kinds.count("out_of_scope") == 10 and kinds.count("concept") == 10
    assert kinds.count("rule") == 5
    assert len({question.id for question in guard}) == 25
    router = run_llm_eval.load_question_file(
        PROJECT_ROOT / settings.paths.eval_router_questions, run_llm_eval.RouterQuestion
    )
    assert len(router) == 10
