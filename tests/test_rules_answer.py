import pytest

from src.config import Settings
from src.data.db import Database
from src.data.tools import get_rules
from src.llm.prompts import RULE_MISSING
from src.rules.store import RuleRow, replace_doc_rules
from tests import test_pass_answer
from tests.test_pass_answer import (
    NEW_RULE,
    FakeLlm,
    ScopedSearch,
    ask,
    calc_reply,
)

database = test_pass_answer.database
settings = test_pass_answer.settings


def make_row(
    doc_id: str,
    stamp: str,
    value: str,
    course: str | None = "BCSE303L",
    rule_type: str = "pass_mark",
) -> RuleRow:
    return RuleRow(
        course_code=course,
        rule_type=rule_type,
        exam_name=None,
        value=value,
        unit="marks",
        source_doc_id=doc_id,
        source_chunk_id=f"{doc_id}-c1",
        page=7,
        ingested_at=stamp,
    )


def save(database: Database, row: RuleRow) -> None:
    database.connection.execute(
        "INSERT OR IGNORE INTO documents (doc_id, file_name, file_hash, doc_type, ingested_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (row.source_doc_id, f"{row.source_doc_id}.pdf", "hash", "rules", row.ingested_at),
    )
    replace_doc_rules(database, row.source_doc_id, [row])


def test_get_rules_returns_newest_row_of_course_and_general_rows(database: Database) -> None:
    save(database, make_row("old", "2025-01-01T00:00:00+00:00", "40"))
    save(database, make_row("new", "2026-06-01T00:00:00+00:00", "50"))
    save(database, make_row("general", "2025-01-01T00:00:00+00:00", "7", None, "attendance"))
    save(database, make_row("other", "2026-01-01T00:00:00+00:00", "35", "BCSE302L"))
    rows = get_rules(database, "bcse303l")
    assert sorted((row.source_doc_id, row.value) for row in rows) == [
        ("general", "7"),
        ("new", "50"),
    ]


def test_row_reaches_prompt_as_authoritative_with_page_and_chunk_id(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(database, make_row("new", "2026-06-01T00:00:00+00:00", "50"))
    llm = FakeLlm(calc_reply(cited_chunk_ids=["new-c1"]))
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    prompt = llm.calc_prompts[0]
    assert "Rule rows (authoritative):" in prompt
    assert "value: 50 marks" in prompt and "page 7" in prompt and "chunk_id 'new-c1'" in prompt
    assert "use the row" in llm.last_calc_messages[0].content
    assert reply.answer.answered
    assert reply.answer.cited_chunk_ids == ["new-c1"]


def test_row_and_chunk_that_differ_give_the_rows_value_in_the_prompt_with_both_sources(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(database, make_row("new", "2026-06-01T00:00:00+00:00", "45"))
    llm = FakeLlm(calc_reply())
    ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    prompt = llm.calc_prompts[0]
    assert "value: 45 marks" in prompt
    assert "Pass needs 50 total." in prompt


def test_row_without_retrieved_chunks_still_answers(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(database, make_row("new", "2026-06-01T00:00:00+00:00", "50"))
    llm = FakeLlm(calc_reply(cited_chunk_ids=["new-c1"]))
    reply = ask("Will I pass OS?", llm, ScopedSearch([]), database, settings, monkeypatch)
    assert reply.answer.answered
    assert reply.sources == []


def test_chunks_only_prompt_has_no_rule_rows_block(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLlm(calc_reply())
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert "Rule rows" not in llm.calc_prompts[0]
    assert reply.answer.answered


def test_no_row_and_no_chunk_gives_rule_missing_without_llm_call(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLlm(calc_reply())
    reply = ask("Will I pass OS?", llm, ScopedSearch([]), database, settings, monkeypatch)
    assert reply.answer.text.endswith(RULE_MISSING)
    assert llm.calc_prompts == []


def test_unsupplied_citation_is_still_rejected_with_rows(
    database: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(database, make_row("new", "2026-06-01T00:00:00+00:00", "50"))
    llm = FakeLlm(calc_reply(cited_chunk_ids=["made-up"]))
    reply = ask("Will I pass OS?", llm, ScopedSearch([NEW_RULE]), database, settings, monkeypatch)
    assert not reply.answer.answered
    assert len(llm.calc_prompts) == 2
