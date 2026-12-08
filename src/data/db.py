import logging
import sqlite3
from pathlib import Path
from types import TracebackType

from src.config import Settings
from src.errors import DatabaseError

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class Database:
    def __init__(self, settings: Settings) -> None:
        self.path = settings.paths.sqlite
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
            self.connection.execute("PRAGMA foreign_keys = ON")
        except (OSError, sqlite3.Error) as error:
            raise DatabaseError(f"Cannot open database {self.path}: {error}") from error
        self.connection.row_factory = sqlite3.Row

    def create_schema(self) -> None:
        try:
            self.connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        except (OSError, sqlite3.Error) as error:
            raise DatabaseError(f"Cannot create schema in {self.path}: {error}") from error
        logger.info("Schema ready in %s", self.path)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.connection.commit()
        else:
            self.connection.rollback()
        self.close()
