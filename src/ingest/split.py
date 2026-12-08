import logging
import re
from collections.abc import Callable

from src.errors import ChunkError

logger = logging.getLogger(__name__)

TokenCounter = Callable[[str], int]
FitsCheck = Callable[[str], bool]
TablePiece = tuple[str, int, int]

TABLE_SEPARATOR_ROW = re.compile(r"^\|?\s*:?-{3,}")
TEXT_SPLITTERS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\n\s*\n"), "\n\n"),
    (re.compile(r"(?<=[.!?])\s+"), " "),
    (re.compile(r"\s+"), " "),
]


def is_table_separator_row(line: str) -> bool:
    return bool(TABLE_SEPARATOR_ROW.match(line.strip()))


def overlap_tail(
    parts: list[str], joiner: str, count_tokens: TokenCounter, overlap: int
) -> list[str]:
    tail: list[str] = []
    for part in reversed(parts):
        candidate = [part, *tail]
        if count_tokens(joiner.join(candidate)) > overlap:
            break
        tail = candidate
    return tail


def pack_parts(
    parts: list[str], joiner: str, fits: FitsCheck, count_tokens: TokenCounter, overlap: int
) -> list[str]:
    windows: list[str] = []
    current: list[str] = []
    for part in parts:
        if current and not fits(joiner.join([*current, part])):
            windows.append(joiner.join(current))
            current = overlap_tail(current, joiner, count_tokens, overlap)
            while current and not fits(joiner.join([*current, part])):
                current = current[1:]
        if not current and not fits(part):
            raise ChunkError(f"Text piece cannot fit max_tokens: {part[:40]!r}")
        current.append(part)
    if current:
        windows.append(joiner.join(current))
    return windows


def merge_adjacent(pieces: list[str], joiner: str, fits: FitsCheck) -> list[str]:
    merged: list[str] = []
    for piece in pieces:
        if merged and fits(f"{merged[-1]}{joiner}{piece}"):
            merged[-1] = f"{merged[-1]}{joiner}{piece}"
            continue
        merged.append(piece)
    return merged


def split_text(
    text: str, fits: FitsCheck, count_tokens: TokenCounter, overlap: int, level: int = 0
) -> list[str]:
    if fits(text):
        return [text]
    if level == len(TEXT_SPLITTERS):
        return pack_parts(list(text), "", fits, count_tokens, 0)
    pattern, joiner = TEXT_SPLITTERS[level]
    pieces: list[str] = []
    pending: list[str] = []
    for part in (part for part in pattern.split(text) if part.strip()):
        if fits(part):
            pending.append(part)
            continue
        pieces += pack_parts(pending, joiner, fits, count_tokens, overlap)
        pending = []
        pieces += split_text(part, fits, count_tokens, overlap, level + 1)
    pieces += pack_parts(pending, joiner, fits, count_tokens, overlap)
    return merge_adjacent(pieces, joiner, fits)


def table_piece(header: str, rows: list[tuple[str, int]]) -> TablePiece:
    body = "\n".join([header, *(row for row, _ in rows)])
    return body, rows[0][1], rows[-1][1]


def split_table(
    lines: list[str], pages: list[int], fits: FitsCheck, count_tokens: TokenCounter, overlap: int
) -> list[TablePiece]:
    header_size = 2 if len(lines) > 1 and is_table_separator_row(lines[1]) else 1
    header = "\n".join(lines[:header_size])

    def fits_with_header(rows_text: str) -> bool:
        return fits(f"{header}\n{rows_text}")

    if not fits_with_header(""):
        logger.warning("Table header on page %d is over max_tokens, splitting as text", pages[0])
        parts = split_text("\n".join(lines), fits, count_tokens, overlap)
        return [(part, pages[0], pages[-1]) for part in parts]
    pieces: list[TablePiece] = []
    group: list[tuple[str, int]] = []
    for row, page_no in zip(lines[header_size:], pages[header_size:], strict=True):
        if fits_with_header(row):
            if group and not fits_with_header("\n".join([*(r for r, _ in group), row])):
                pieces.append(table_piece(header, group))
                group = []
            group.append((row, page_no))
            continue
        if group:
            pieces.append(table_piece(header, group))
            group = []
        logger.warning("Table row on page %d is over max_tokens, splitting the row", page_no)
        parts = split_text(row, fits_with_header, count_tokens, overlap)
        pieces += [(f"{header}\n{part}", page_no, page_no) for part in parts]
    if group:
        pieces.append(table_piece(header, group))
    return pieces or [(header, pages[0], pages[-1])]
