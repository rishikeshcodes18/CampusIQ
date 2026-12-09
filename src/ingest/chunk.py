import hashlib
import logging
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoTokenizer

from src.config import Settings
from src.errors import ChunkError
from src.ingest.classify import DocClassification, DocType
from src.ingest.extract import PageRecord
from src.ingest.sections import Block, Section, parse_sections
from src.ingest.split import FitsCheck, TokenCounter, split_table, split_text

logger = logging.getLogger(__name__)

Ratio = Annotated[float, Field(ge=0.0, le=1.0)]

PATH_SEPARATOR = " > "
CHUNK_ID_LENGTH = 16


class ChunkRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    doc_type: DocType | None
    course_code: str | None
    module_no: int | None
    heading_path: str
    page_start: int
    page_end: int
    text: str
    extract_conf: Ratio
    min_digit_conf: Ratio
    source: Literal["text", "ocr"]
    is_latest: bool = True
    applies_to_batch: str = "all"
    ingested_at: str | None = None


@dataclass(frozen=True)
class Piece:
    body: str
    page_start: int
    page_end: int
    block_index: int


def load_token_counter(settings: Settings) -> TokenCounter:
    tokenizer = AutoTokenizer.from_pretrained(settings.models.embedding_tokenizer)

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=True, verbose=False))

    return count_tokens


def render(heading_path: str, body: str) -> str:
    return f"{heading_path}\n\n{body}"


def path_of(section: Section, doc_title: str) -> str:
    return PATH_SEPARATOR.join(section.titles or [doc_title])


def is_mergeable_sibling(previous: Section, section: Section) -> bool:
    return (
        bool(previous.titles)
        and len(previous.titles) == len(section.titles)
        and previous.titles[:-1] == section.titles[:-1]
        and previous.module_no == section.module_no
    )


def blocks_for_merge(section: Section) -> list[Block]:
    title = section.titles[-1]
    if section.body.lstrip("*_ ").startswith(title):
        return section.blocks
    title_block = Block(kind="text", lines=[title], pages=[section.blocks[0].pages[0]])
    return [title_block, *section.blocks]


def try_merge_into(
    previous: Section,
    section: Section,
    heading_path: str,
    count_tokens: TokenCounter,
    settings: Settings,
) -> bool:
    if count_tokens(render(heading_path, previous.body)) >= settings.chunk.min_tokens:
        return False
    merged_blocks = [*previous.blocks, *blocks_for_merge(section)]
    merged_body = Section(previous.titles, previous.module_no, merged_blocks).body
    if count_tokens(render(heading_path, merged_body)) > settings.chunk.max_tokens:
        return False
    previous.blocks = merged_blocks
    return True


def merge_small_sections(
    sections: list[Section], doc_title: str, count_tokens: TokenCounter, settings: Settings
) -> list[Section]:
    merged: list[Section] = []
    for section in sections:
        previous = merged[-1] if merged else None
        if previous is not None and is_mergeable_sibling(previous, section):
            heading_path = path_of(previous, doc_title)
            if try_merge_into(previous, section, heading_path, count_tokens, settings):
                continue
        merged.append(section)
    return merged


def combine_neighbor_pieces(pieces: list[Piece], fits: FitsCheck) -> list[Piece]:
    combined: list[Piece] = []
    for piece in pieces:
        previous = combined[-1] if combined else None
        if previous is not None and previous.block_index != piece.block_index:
            joined_body = f"{previous.body}\n{piece.body}"
            if fits(joined_body):
                combined[-1] = Piece(
                    joined_body, previous.page_start, piece.page_end, piece.block_index
                )
                continue
        combined.append(piece)
    return combined


def section_pieces(
    section: Section, heading_path: str, count_tokens: TokenCounter, settings: Settings
) -> list[Piece]:
    overlap = settings.chunk.overlap_tokens

    def fits(body: str) -> bool:
        return count_tokens(render(heading_path, body)) <= settings.chunk.max_tokens

    if fits(section.body):
        section_pages = [page_no for block in section.blocks for page_no in block.pages]
        return [Piece(section.body, min(section_pages), max(section_pages), 0)]
    pieces: list[Piece] = []
    for block_index, block in enumerate(section.blocks):
        if block.kind == "table":
            parts = split_table(block.lines, block.pages, fits, count_tokens, overlap)
        else:
            texts = split_text(block.text, fits, count_tokens, overlap)
            parts = [(text, block.pages[0], block.pages[-1]) for text in texts]
        pieces += [Piece(body, start, end, block_index) for body, start, end in parts]
    return combine_neighbor_pieces(pieces, fits)


def make_chunk_id(doc_id: str, heading_path: str, part_index: int) -> str:
    key = f"{doc_id}|{heading_path}|{part_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:CHUNK_ID_LENGTH]


def build_chunk(
    doc_id: str,
    classification: DocClassification,
    section: Section,
    heading_path: str,
    piece: Piece,
    part_index: int,
    pages_by_no: dict[int, PageRecord],
) -> ChunkRecord:
    covered_pages = [
        pages_by_no[page_no]
        for page_no in range(piece.page_start, piece.page_end + 1)
        if page_no in pages_by_no
    ]
    return ChunkRecord(
        chunk_id=make_chunk_id(doc_id, heading_path, part_index),
        doc_id=doc_id,
        doc_type=classification.doc_type,
        course_code=classification.course_code,
        module_no=section.module_no,
        heading_path=heading_path,
        page_start=piece.page_start,
        page_end=piece.page_end,
        text=render(heading_path, piece.body),
        extract_conf=min(page.extract_conf for page in covered_pages),
        min_digit_conf=min(page.min_digit_conf for page in covered_pages),
        source="ocr" if any(page.source == "ocr" for page in covered_pages) else "text",
    )


def check_pages_ready(doc_id: str, pages: list[PageRecord]) -> None:
    unready = [page.page_no for page in pages if page.extract_conf is None]
    unready += [page.page_no for page in pages if page.min_digit_conf is None]
    if unready:
        raise ChunkError(f"Pages {sorted(set(unready))} of {doc_id} still need OCR")


def check_heading_path_fits(
    heading_path: str, count_tokens: TokenCounter, settings: Settings
) -> None:
    limit = settings.chunk.max_tokens - settings.chunk.min_tokens
    if count_tokens(heading_path) > limit:
        raise ChunkError(f"Heading path is over {limit} tokens: {heading_path[:80]}")


def chunk_document(
    doc_id: str,
    doc_title: str,
    pages: list[PageRecord],
    classification: DocClassification,
    count_tokens: TokenCounter,
    settings: Settings,
) -> list[ChunkRecord]:
    check_pages_ready(doc_id, pages)
    pages_by_no = {page.page_no: page for page in pages}
    sections = parse_sections(pages, classification.doc_type, settings.chunk)
    if classification.doc_type != "pyq":
        sections = merge_small_sections(sections, doc_title, count_tokens, settings)
    part_counts: dict[str, int] = {}
    chunks: list[ChunkRecord] = []
    for section in sections:
        heading_path = path_of(section, doc_title)
        check_heading_path_fits(heading_path, count_tokens, settings)
        for piece in section_pieces(section, heading_path, count_tokens, settings):
            part_index = part_counts.get(heading_path, 0)
            part_counts[heading_path] = part_index + 1
            chunks.append(
                build_chunk(
                    doc_id, classification, section, heading_path, piece, part_index, pages_by_no
                )
            )
    logger.info("Chunked %s into %d chunks from %d sections", doc_id, len(chunks), len(sections))
    return chunks
