import logging
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Literal

import jwt
from passlib.context import CryptContext
from pydantic import ValidationError

from src.config import Settings
from src.data.db import Database
from src.data.tools import Caller
from src.errors import AuthError, DatabaseError

logger = logging.getLogger(__name__)

WRONG_LOGIN = "Wrong user id or password"
INVALID_TOKEN = "Invalid or expired token"
BCRYPT_MAX_BYTES = 72

SELECT_USER = "SELECT user_id, role, student_id, password_hash FROM users WHERE user_id = ?"
INSERT_USER = "INSERT INTO users (user_id, student_id, role, password_hash) VALUES (?, ?, ?, ?)"

password_context = CryptContext(schemes=["bcrypt"], bcrypt__truncate_error=True)


def hash_password(password: str) -> str:
    try:
        return password_context.hash(password)
    except ValueError as error:
        raise AuthError(f"Password cannot be used: {error}") from error


def verify_password(password: str, password_hash: str) -> bool:
    if len(password.encode("utf-8")) > BCRYPT_MAX_BYTES:
        password_context.dummy_verify()
        return False
    try:
        return password_context.verify(password, password_hash)
    except ValueError:
        return False


def create_user(
    database: Database,
    user_id: str,
    password: str,
    role: Literal["student", "admin"],
    student_id: str | None,
) -> Caller:
    password_hash = hash_password(password)
    try:
        database.connection.execute(INSERT_USER, (user_id, student_id, role, password_hash))
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot create user {user_id}: {error}") from error
    return Caller(user_id=user_id, role=role, student_id=student_id)


def authenticate(database: Database, user_id: str, password: str) -> Caller:
    try:
        row = database.connection.execute(SELECT_USER, (user_id,)).fetchone()
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot read user {user_id}: {error}") from error
    if row is None:
        password_context.dummy_verify()
        logger.info("Login failed: unknown user %s", user_id)
        raise AuthError(WRONG_LOGIN)
    if not verify_password(password, row["password_hash"]):
        logger.info("Login failed: wrong password for %s", user_id)
        raise AuthError(WRONG_LOGIN)
    return Caller(user_id=row["user_id"], role=row["role"], student_id=row["student_id"])


def read_jwt_secret(settings: Settings) -> str:
    secret = os.environ.get(settings.auth.jwt_secret_env, "")
    if len(secret.encode("utf-8")) < settings.auth.jwt_secret_min_bytes:
        raise AuthError(
            f"Set environment variable {settings.auth.jwt_secret_env} to a secret of at least "
            f"{settings.auth.jwt_secret_min_bytes} bytes"
        )
    return secret


def create_access_token(
    caller: Caller, settings: Settings, secret: str, issued_at: datetime | None = None
) -> str:
    issued = issued_at or datetime.now(UTC)
    claims = {
        "sub": caller.user_id,
        "role": caller.role,
        "student_id": caller.student_id,
        "iat": issued,
        "exp": issued + timedelta(minutes=settings.auth.jwt_expiry_min),
    }
    return jwt.encode(claims, secret, algorithm=settings.auth.jwt_algorithm)


def decode_access_token(token: str, settings: Settings, secret: str) -> Caller:
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[settings.auth.jwt_algorithm],
            options={"require": ["sub", "role", "exp", "iat"]},
        )
        return Caller(
            user_id=claims["sub"], role=claims["role"], student_id=claims.get("student_id")
        )
    except (jwt.PyJWTError, ValidationError) as error:
        logger.info("Token rejected: %s", error)
        raise AuthError(INVALID_TOKEN) from error
