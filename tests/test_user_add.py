from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from src import cli
from src.api.auth import authenticate
from src.config import Settings, load_settings
from src.data.db import Database
from src.data.tools import Caller
from src.errors import AuthError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEED_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S001', 'Alice Fake', 1, 1, '2023');
"""


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"]["sqlite"] = str(tmp_path / "test.db")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.fixture
def settings(config_path: Path) -> Iterator[Settings]:
    loaded = load_settings(config_path)
    with Database(loaded) as database:
        database.create_schema()
        database.connection.executescript(SEED_SQL)
    yield loaded


def type_passwords(monkeypatch: pytest.MonkeyPatch, *answers: str) -> None:
    replies = iter(answers)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: next(replies))


def run_cli(config_path: Path, *args: str) -> int:
    return cli.main(["--config", str(config_path), *args])


def count_users(settings: Settings) -> int:
    with Database(settings) as database:
        return database.connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def test_student_and_admin_can_log_in(
    config_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    type_passwords(monkeypatch, "alice-pass", "alice-pass", "admin-pass", "admin-pass")
    student_args = ("user", "add", "u_alice", "--role", "student", "--student-id", "S001")
    assert run_cli(config_path, *student_args) == 0
    assert run_cli(config_path, "user", "add", "u_admin", "--role", "admin") == 0
    with Database(settings) as database:
        student = authenticate(database, "u_alice", "alice-pass")
        admin = authenticate(database, "u_admin", "admin-pass")
    assert student == Caller(user_id="u_alice", role="student", student_id="S001")
    assert admin == Caller(user_id="u_admin", role="admin", student_id=None)


def test_password_is_not_an_argument(config_path: Path, settings: Settings) -> None:
    with pytest.raises(SystemExit):
        run_cli(config_path, "user", "add", "u_admin", "--role", "admin", "--password", "x")


def test_mismatched_or_empty_password_creates_no_user(
    config_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    type_passwords(monkeypatch, "one-pass", "two-pass", "")
    assert run_cli(config_path, "user", "add", "u_admin", "--role", "admin") == 1
    assert run_cli(config_path, "user", "add", "u_admin", "--role", "admin") == 1
    assert count_users(settings) == 0


@pytest.mark.parametrize(
    "flags",
    [
        ("--role", "student"),
        ("--role", "admin", "--student-id", "S001"),
        ("--role", "student", "--student-id", "S999"),
    ],
)
def test_bad_student_id_flags_create_no_user(
    config_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    type_passwords(monkeypatch, "some-pass", "some-pass")
    assert run_cli(config_path, "user", "add", "u_new", *flags) == 1
    assert count_users(settings) == 0


def test_wrong_password_fails_after_user_add(
    config_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    type_passwords(monkeypatch, "admin-pass", "admin-pass")
    assert run_cli(config_path, "user", "add", "u_admin", "--role", "admin") == 0
    with Database(settings) as database, pytest.raises(AuthError):
        authenticate(database, "u_admin", "wrong-pass")
