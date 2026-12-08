from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest

from src.api.auth import (
    authenticate,
    create_access_token,
    create_user,
    decode_access_token,
    hash_password,
    read_jwt_secret,
    verify_password,
)
from src.config import Settings, load_settings
from src.data.db import Database
from src.data.tools import Caller
from src.errors import AuthError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SECRET = "test-secret-that-is-long-enough-for-hs256"
OTHER_SECRET = "another-secret-that-is-long-enough-hs256"

SEED_SQL = """
INSERT INTO departments (dept_id, name) VALUES (1, 'CSE');
INSERT INTO classes (class_id, dept_id, name) VALUES (1, 1, 'CSE-A');
INSERT INTO students VALUES ('S001', 'Alice Fake', 1, 1, '2023');
"""


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(PROJECT_ROOT / "config.yaml")
    paths = base.paths.model_copy(update={"sqlite": tmp_path / "test.db"})
    return base.model_copy(update={"paths": paths})


@pytest.fixture
def database(settings: Settings) -> Iterator[Database]:
    with Database(settings) as opened:
        opened.create_schema()
        opened.connection.executescript(SEED_SQL)
        create_user(opened, "u_alice", "alice-pass", "student", "S001")
        create_user(opened, "u_admin", "admin-pass", "admin", None)
        yield opened


def test_hash_is_not_plain_and_verifies() -> None:
    password_hash = hash_password("secret-pass")
    assert password_hash != "secret-pass"
    assert verify_password("secret-pass", password_hash)
    assert not verify_password("wrong-pass", password_hash)


def test_right_password_returns_caller(database: Database) -> None:
    caller = authenticate(database, "u_alice", "alice-pass")
    assert caller == Caller(user_id="u_alice", role="student", student_id="S001")
    admin = authenticate(database, "u_admin", "admin-pass")
    assert admin.role == "admin" and admin.student_id is None


def test_wrong_password_fails(database: Database) -> None:
    with pytest.raises(AuthError, match="Wrong user id or password"):
        authenticate(database, "u_alice", "admin-pass")


def test_unknown_user_fails_with_same_message(database: Database) -> None:
    with pytest.raises(AuthError, match="Wrong user id or password"):
        authenticate(database, "u_nobody", "alice-pass")


def test_too_long_password_is_refused() -> None:
    with pytest.raises(AuthError):
        hash_password("x" * 100)


def test_password_over_bcrypt_limit_never_verifies() -> None:
    password_hash = hash_password("a" * 72)
    assert verify_password("a" * 72, password_hash)
    assert not verify_password("a" * 72 + "zzz", password_hash)


def test_token_round_trip_keeps_claims(settings: Settings) -> None:
    caller = Caller(user_id="u_alice", role="student", student_id="S001")
    token = create_access_token(caller, settings, SECRET)
    assert decode_access_token(token, settings, SECRET) == caller


def test_expired_token_fails(settings: Settings) -> None:
    caller = Caller(user_id="u_alice", role="student", student_id="S001")
    issued = datetime.now(UTC) - timedelta(minutes=settings.auth.jwt_expiry_min + 1)
    token = create_access_token(caller, settings, SECRET, issued_at=issued)
    with pytest.raises(AuthError, match="Invalid or expired token"):
        decode_access_token(token, settings, SECRET)


def test_token_still_valid_just_before_expiry(settings: Settings) -> None:
    caller = Caller(user_id="u_alice", role="student", student_id="S001")
    issued = datetime.now(UTC) - timedelta(minutes=settings.auth.jwt_expiry_min - 1)
    token = create_access_token(caller, settings, SECRET, issued_at=issued)
    assert decode_access_token(token, settings, SECRET) == caller


def test_token_signed_with_other_secret_fails(settings: Settings) -> None:
    caller = Caller(user_id="u_alice", role="student", student_id="S001")
    token = create_access_token(caller, settings, OTHER_SECRET)
    with pytest.raises(AuthError):
        decode_access_token(token, settings, SECRET)


def test_tampered_student_id_fails(settings: Settings) -> None:
    caller = Caller(user_id="u_alice", role="student", student_id="S001")
    token = create_access_token(caller, settings, SECRET)
    claims = jwt.decode(token, options={"verify_signature": False})
    forged = jwt.encode({**claims, "student_id": "S002"}, "x" * 40, algorithm="HS256")
    with pytest.raises(AuthError):
        decode_access_token(forged, settings, SECRET)


def test_unsigned_token_fails(settings: Settings) -> None:
    now = datetime.now(UTC)
    claims = {"sub": "u_admin", "role": "admin", "iat": now, "exp": now + timedelta(hours=1)}
    unsigned = jwt.encode(claims, None, algorithm="none")
    with pytest.raises(AuthError):
        decode_access_token(unsigned, settings, SECRET)


def test_token_with_bad_role_fails(settings: Settings) -> None:
    now = datetime.now(UTC)
    claims = {"sub": "u_x", "role": "root", "iat": now, "exp": now + timedelta(hours=1)}
    token = jwt.encode(claims, SECRET, algorithm=settings.auth.jwt_algorithm)
    with pytest.raises(AuthError):
        decode_access_token(token, settings, SECRET)


def test_missing_or_short_secret_is_refused(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(settings.auth.jwt_secret_env, raising=False)
    with pytest.raises(AuthError, match=settings.auth.jwt_secret_env):
        read_jwt_secret(settings)
    monkeypatch.setenv(settings.auth.jwt_secret_env, "short")
    with pytest.raises(AuthError):
        read_jwt_secret(settings)
    monkeypatch.setenv(settings.auth.jwt_secret_env, SECRET)
    assert read_jwt_secret(settings) == SECRET
