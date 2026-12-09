import json
import sqlite3
from pathlib import Path

import pytest

from src import cli
from src.config import Settings, load_settings
from src.llm.client import ChatMessage
from src.rules.extract import value_in_chunk
from src.rules.store import RuleRow, active_rules
from tests.test_cli import HashingEmbedder, count_words, write_config, write_pdf

RULES_FILE = "academic_regulations_2024.pdf"
RULES_DOC_ID = "academic_regulations_2024"
NEWER_FILE = "academic_regulations_2025.pdf"
RULES_LINES = [
    "Academic Regulations",
    "3.2 Attendance. A student must attend at least 75 percent of classes.",
    "3.4 Pass mark. A student needs a total of 50 marks to pass a theory course.",
]
REPLY_BY_KEYWORD = {
    "Attendance": {"rule_type": "attendance", "exam_name": None, "value": "75", "unit": "percent"},
    "Pass mark": {"rule_type": "pass_mark", "exam_name": None, "value": "50", "unit": "marks"},
}
BOGUS = [
    {"rule_type": "pass_mark", "exam_name": None, "value": "99", "unit": "marks"},
    {"rule_type": "library_fine", "exam_name": None, "value": "75", "unit": "rupees"},
]


class FakeRuleClient:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[ChatMessage], response_format: object = None) -> str:
        self.calls += 1
        text = messages[-1].content
        found = [rule for keyword, rule in REPLY_BY_KEYWORD.items() if keyword in text]
        return json.dumps({"rules": [*found, *BOGUS]})


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> FakeRuleClient:
    fake = FakeRuleClient()
    monkeypatch.setattr(cli, "Embedder", HashingEmbedder)
    monkeypatch.setattr(cli, "load_token_counter", lambda settings: count_words)
    monkeypatch.setattr(cli, "load_classifier_llm", lambda settings: fake)
    return fake


@pytest.fixture
def documents(tmp_path: Path) -> Path:
    folder = tmp_path / "documents"
    folder.mkdir()
    write_pdf(folder / RULES_FILE, RULES_LINES)
    return folder


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    return write_config(tmp_path)


def ingest(config_path: Path, path: Path) -> int:
    return cli.main(["--config", str(config_path), "ingest", str(path)])


def read_rules(config_path: Path) -> list[sqlite3.Row]:
    settings = load_settings(config_path)
    connection = sqlite3.connect(settings.paths.sqlite)
    connection.row_factory = sqlite3.Row
    rows = connection.execute("SELECT * FROM rules ORDER BY rule_type").fetchall()
    connection.close()
    return rows


def test_fixture_doc_gives_expected_rows_and_drops_bad_ones(
    client: FakeRuleClient, documents: Path, config_path: Path
) -> None:
    assert ingest(config_path, documents) == 0
    rows = read_rules(config_path)
    assert [(row["rule_type"], row["value"], row["unit"]) for row in rows] == [
        ("attendance", "75", "percent"),
        ("pass_mark", "50", "marks"),
    ]
    assert {row["source_doc_id"] for row in rows} == {RULES_DOC_ID}
    assert all(row["source_chunk_id"] and row["page"] == 1 and row["ingested_at"] for row in rows)


def test_unchanged_reingest_keeps_rows_and_skips_the_model(
    client: FakeRuleClient, documents: Path, config_path: Path
) -> None:
    ingest(config_path, documents)
    calls = client.calls
    before = [dict(row) for row in read_rules(config_path)]
    assert ingest(config_path, documents) == 0
    assert client.calls == calls
    assert [dict(row) for row in read_rules(config_path)] == before


def test_changed_file_replaces_its_rows(
    client: FakeRuleClient, documents: Path, config_path: Path
) -> None:
    ingest(config_path, documents)
    before = {row["ingested_at"] for row in read_rules(config_path)}
    write_pdf(
        documents / RULES_FILE, [*RULES_LINES[:2], "3.4 Pass mark. A total of 50 marks passes."]
    )
    assert ingest(config_path, documents) == 0
    after = read_rules(config_path)
    assert [row["rule_type"] for row in after] == ["attendance", "pass_mark"]
    assert all(row["ingested_at"] not in before for row in after)


def test_delete_doc_removes_its_rows(
    client: FakeRuleClient, documents: Path, config_path: Path
) -> None:
    ingest(config_path, documents)
    settings = load_settings(config_path)
    connection = sqlite3.connect(settings.paths.sqlite)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("DELETE FROM documents WHERE doc_id = ?", (RULES_DOC_ID,))
    connection.commit()
    assert connection.execute("SELECT COUNT(*) FROM rules").fetchone()[0] == 0
    connection.close()


def test_calendar_doc_is_not_read_for_rules(
    client: FakeRuleClient, documents: Path, config_path: Path
) -> None:
    calendar = documents / "calendar"
    calendar.mkdir()
    write_pdf(
        calendar / "academic_calendar_winter.pdf", ["Academic Calendar", "Classes start 2 January."]
    )
    cli.main(["--config", str(config_path), "ingest", str(calendar)])
    assert client.calls == 0
    assert read_rules(config_path) == []


def make_row(doc_id: str, stamp: str, value: str, exam: str | None = None) -> RuleRow:
    return RuleRow(
        course_code="BCSE302L",
        rule_type="pass_mark",
        exam_name=exam,
        value=value,
        unit="marks",
        source_doc_id=doc_id,
        source_chunk_id=f"{doc_id}-c1",
        page=1,
        ingested_at=stamp,
    )


def test_newer_doc_wins_for_the_same_course_and_rule() -> None:
    old = make_row("old_doc", "2026-01-01T00:00:00+00:00", "50")
    new = make_row("new_doc", "2026-06-01T00:00:00+00:00", "40")
    other = make_row("old_doc", "2026-01-01T00:00:00+00:00", "40", exam="FAT")
    assert active_rules([old, new, other]) == [new, other]


def test_rules_list_prints_active_and_old_rows(
    client: FakeRuleClient,
    documents: Path,
    config_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest(config_path, documents)
    write_pdf(
        documents / NEWER_FILE,
        ["Academic Regulations", "3.4 Pass mark. A student needs a total of 50 marks to pass."],
    )
    ingest(config_path, documents)
    capsys.readouterr()
    assert cli.main(["--config", str(config_path), "rules-list"]) == 0
    printed = capsys.readouterr().out
    assert "pass_mark" in printed and "active" in printed and "old" in printed
    assert cli.main(["--config", str(config_path), "rules-list", "--course", "NOPE"]) == 0
    assert "0 rules." in capsys.readouterr().out


def test_config_has_rule_types_and_prompt() -> None:
    settings: Settings = load_settings(Path(__file__).resolve().parent.parent / "config.yaml")
    assert "pass_mark" in settings.rules.rule_types
    assert "{rule_types}" in settings.rules.prompt


@pytest.mark.parametrize(
    ("value", "text", "expected"),
    [
        ("50", "a total of 50 marks", True),
        ("50", "a total of 150 marks", False),
        ("50", "a total of 2.50 marks", False),
        ("50", "a total of 50.5 marks", False),
        ("75 percent", "at least 75\n percent of classes", True),
    ],
)
def test_value_must_appear_as_written(value: str, text: str, expected: bool) -> None:
    assert value_in_chunk(value, text) is expected
