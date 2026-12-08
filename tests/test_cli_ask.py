from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src import cli
from src.api.auth import create_user
from src.config import Settings
from src.data.db import Database
from src.data.tools import Caller
from src.llm.ask import AskServices

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEED_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S001', 'Alice Fake', 1, 1, '2023');
"""


class AskSpy:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Caller | None, bool]] = []

    def __call__(
        self,
        question: str,
        turns: list[object],
        today: object,
        services: AskServices,
        settings: Settings,
        caller: Caller | None = None,
    ) -> SimpleNamespace:
        self.calls.append((question, caller, services.database is not None))
        return SimpleNamespace(question=question, answer=SimpleNamespace(text="ok"))


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"]["sqlite"] = str(tmp_path / "test.db")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    settings = cli.load_settings(path)
    with Database(settings) as database:
        database.create_schema()
        database.connection.executescript(SEED_SQL)
        create_user(database, "stu1", "stu-pass", "student", "S001")
    return path


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> AskSpy:
    ask_spy = AskSpy()
    monkeypatch.setattr(cli, "answer_question", ask_spy)
    monkeypatch.setattr(cli, "OllamaClient", lambda settings: object())
    monkeypatch.setattr(
        cli,
        "load_ask_services",
        lambda settings, client: AskServices(search=None, client=client, courses=[]),
    )
    monkeypatch.setattr(cli, "format_reply", lambda reply: reply.answer.text)
    return ask_spy


def type_password(monkeypatch: pytest.MonkeyPatch, password: str) -> None:
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: password)


def test_ask_with_user_passes_caller_and_database(
    config_path: Path, spy: AskSpy, monkeypatch: pytest.MonkeyPatch
) -> None:
    type_password(monkeypatch, "stu-pass")
    args = ["--config", str(config_path), "ask", "Will I pass BCSE302L?", "--user", "stu1"]
    assert cli.main(args) == 0
    caller = Caller(user_id="stu1", role="student", student_id="S001")
    assert spy.calls == [("Will I pass BCSE302L?", caller, True)]


def test_wrong_password_asks_nothing(
    config_path: Path, spy: AskSpy, monkeypatch: pytest.MonkeyPatch
) -> None:
    type_password(monkeypatch, "wrong-pass")
    args = ["--config", str(config_path), "ask", "Will I pass BCSE302L?", "--user", "stu1"]
    assert cli.main(args) == 1
    assert spy.calls == []


def test_ask_without_user_has_no_caller_or_database(config_path: Path, spy: AskSpy) -> None:
    assert cli.main(["--config", str(config_path), "ask", "What is the attendance rule?"]) == 0
    assert spy.calls == [("What is the attendance rule?", None, False)]
