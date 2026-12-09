import logging
import sqlite3

from pydantic import BaseModel, ConfigDict

from src.data.db import Database
from src.errors import DatabaseError

logger = logging.getLogger(__name__)

DELETE_DOC_RULES = "DELETE FROM rules WHERE source_doc_id = ?"
INSERT_RULE = (
    "INSERT INTO rules (course_code, rule_type, exam_name, value, unit, source_doc_id, "
    "source_chunk_id, page, ingested_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
SELECT_RULES = (
    "SELECT course_code, rule_type, exam_name, value, unit, source_doc_id, source_chunk_id, "
    "page, ingested_at FROM rules"
)


class RuleRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    course_code: str | None
    rule_type: str
    exam_name: str | None
    value: str
    unit: str | None
    source_doc_id: str
    source_chunk_id: str
    page: int
    ingested_at: str


def rule_key(row: RuleRow) -> tuple[str | None, str, str | None]:
    return (row.course_code, row.rule_type, row.exam_name)


def replace_doc_rules(database: Database, doc_id: str, rows: list[RuleRow]) -> None:
    values = [
        (
            row.course_code,
            row.rule_type,
            row.exam_name,
            row.value,
            row.unit,
            row.source_doc_id,
            row.source_chunk_id,
            row.page,
            row.ingested_at,
        )
        for row in rows
    ]
    try:
        database.connection.execute(DELETE_DOC_RULES, (doc_id,))
        database.connection.executemany(INSERT_RULE, values)
        database.connection.commit()
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot save rules of {doc_id}: {error}") from error
    logger.info("Saved %d rules of doc %s", len(rows), doc_id)


def list_rules(database: Database, course_code: str | None = None) -> list[RuleRow]:
    sql = SELECT_RULES
    params: tuple[str, ...] = ()
    if course_code is not None:
        sql += " WHERE course_code = ?"
        params = (course_code,)
    sql += " ORDER BY course_code, rule_type, exam_name, ingested_at DESC, rule_id"
    try:
        found = database.connection.execute(sql, params).fetchall()
    except sqlite3.Error as error:
        raise DatabaseError(f"Cannot read rules: {error}") from error
    return [RuleRow(**dict(row)) for row in found]


def active_flags(rows: list[RuleRow]) -> list[bool]:
    newest: dict[tuple[str | None, str, str | None], tuple[str, str]] = {}
    for row in rows:
        stamp = (row.ingested_at, row.source_doc_id)
        key = rule_key(row)
        if key not in newest or stamp > newest[key]:
            newest[key] = stamp
    return [(row.ingested_at, row.source_doc_id) == newest[rule_key(row)] for row in rows]


def active_rules(rows: list[RuleRow]) -> list[RuleRow]:
    return [row for row, active in zip(rows, active_flags(rows), strict=True) if active]
