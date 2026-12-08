import re
from dataclasses import dataclass, field, replace
from typing import Literal

from src.config import ChunkConfig
from src.ingest.extract import PageRecord
from src.ingest.split import is_table_separator_row

HeadingTag = Literal["module", "question"]

BOUNDARY_ENDINGS = (".", ":", ";", "?", "!", ")", "*")
MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
NUMBERED_CLAUSE = re.compile(r"^(\d+(?:\.\d+)*)\s+\S")
PLAIN_CLAUSE_TITLE = re.compile(r"^\d+(?:\.\d+)*\s+[A-Z'\"‘“(]")
BOLD_NUMBERED_CLAUSE = re.compile(r"^\*\*(\d+(?:\.\d+)*)\.?\s+[^*].*\*\*$")
WHOLE_LINE_BOLD = re.compile(r"^\*\*[^*]+\*\*$")
MODULE_LINE = re.compile(r"^[*_]*\s*(?:module|unit)\s*[-:]?\s*(\d+)\b", re.IGNORECASE)
QUESTION_LINE = re.compile(r"^[*_]*\s*(?:Q\.?\s*)?(\d+)\s*[.)]\s+\S", re.IGNORECASE)


@dataclass(frozen=True)
class Heading:
    title: str
    keep_line: bool
    markdown_level: int | None
    number: tuple[int, ...] | None
    tag: HeadingTag | None


@dataclass(frozen=True)
class HeadingEntry:
    level: int
    title: str
    number: tuple[int, ...] | None
    is_plain: bool = False


@dataclass
class Block:
    kind: Literal["text", "table"]
    lines: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    closed: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()


@dataclass
class Section:
    titles: list[str]
    module_no: int | None
    blocks: list[Block] = field(default_factory=list)
    dropped_heading: str = ""
    heading_page: int = 0

    @property
    def body(self) -> str:
        return "\n".join(block.text for block in self.blocks if block.text)


def short_title(line: str, short_title_words: int) -> str:
    return " ".join(line.strip("*_ ").split()[:short_title_words])


def clause_number(text: str) -> tuple[int, ...] | None:
    clause_match = NUMBERED_CLAUSE.match(text)
    if clause_match is None:
        return None
    return tuple(int(part) for part in clause_match.group(1).split("."))


def detect_heading(
    line: str, doc_type: str | None, after_boundary: bool, chunk_config: ChunkConfig
) -> Heading | None:
    markdown_match = MARKDOWN_HEADING.match(line)
    if markdown_match and len(markdown_match.group(2).split()) <= chunk_config.max_heading_words:
        title = markdown_match.group(2).strip("*_ ")
        tag = "module" if doc_type == "syllabus" and MODULE_LINE.match(title) else None
        return Heading(title, False, len(markdown_match.group(1)), clause_number(title), tag)
    if doc_type == "syllabus" and MODULE_LINE.match(line):
        return Heading(
            short_title(line, chunk_config.short_title_words), True, None, None, "module"
        )
    question_match = QUESTION_LINE.match(line)
    if doc_type == "pyq" and question_match:
        return Heading(f"Q{question_match.group(1)}", True, None, None, "question")
    bold_match = BOLD_NUMBERED_CLAUSE.match(line)
    if bold_match:
        number = tuple(int(part) for part in bold_match.group(1).split("."))
        return Heading(line.strip("*_ "), False, None, number, None)
    number = clause_number(line)
    if number is not None and after_boundary and PLAIN_CLAUSE_TITLE.match(line):
        return Heading(short_title(line, chunk_config.short_title_words), True, None, number, None)
    return None


def is_proper_prefix(prefix: tuple[int, ...], number: tuple[int, ...]) -> bool:
    return len(prefix) < len(number) and number[: len(prefix)] == prefix


def as_list_item(stack: list[HeadingEntry], heading: Heading) -> Heading:
    numbered = [entry.number for entry in stack if entry.number is not None]
    styled_tops = [entry.number[0] for entry in stack if entry.number and not entry.is_plain]
    if heading.number is None or len(heading.number) != 1 or not styled_tops:
        return heading
    item_no = heading.number[0]
    if item_no >= styled_tops[0]:
        return heading
    parent = numbered[-1]
    if item_no > 1 and len(parent) > 1 and parent[-1] == item_no - 1:
        parent = parent[:-1]
    return replace(heading, number=(*parent, item_no))


def push_heading(
    stack: list[HeadingEntry], heading: Heading, tag_levels: dict[HeadingTag, int]
) -> None:
    next_level = stack[-1].level + 1 if stack else 1
    if heading.markdown_level is not None:
        level = heading.markdown_level
    elif heading.tag is not None:
        level = tag_levels.get(heading.tag, next_level)
    else:
        heading = as_list_item(stack, heading)
        while (
            stack
            and stack[-1].number is not None
            and not is_proper_prefix(stack[-1].number, heading.number or ())
        ):
            stack.pop()
        level = stack[-1].level + 1 if stack else 1
    while stack and stack[-1].level >= level:
        stack.pop()
    if heading.tag is not None:
        tag_levels[heading.tag] = level
    stack.append(HeadingEntry(level, heading.title, heading.number, heading.keep_line))


def find_module_no(titles: list[str], doc_type: str | None) -> int | None:
    if doc_type != "syllabus":
        return None
    for title in reversed(titles):
        module_match = MODULE_LINE.match(title)
        if module_match:
            return int(module_match.group(1))
    return None


def start_block(section: Section, kind: Literal["text", "table"], line: str, page_no: int) -> None:
    section.blocks.append(Block(kind=kind, lines=[line.rstrip()], pages=[page_no]))


def last_text_line(block: Block) -> str:
    return next((line.strip() for line in reversed(block.lines) if line.strip()), "")


def continues_across_page(block: Block, line: str) -> bool:
    last_line = last_text_line(block)
    return bool(line.strip()) and bool(last_line) and not is_boundary_line(last_line)


def drop_trailing_blank_lines(block: Block) -> None:
    while block.lines and not block.lines[-1].strip():
        block.lines.pop()
        block.pages.pop()


def add_line(section: Section, line: str, page_no: int) -> None:
    kind = "table" if line.lstrip().startswith("|") else "text"
    last_block = section.blocks[-1] if section.blocks else None
    is_blank = not line.strip()
    if last_block is not None and last_block.kind == "table" and not last_block.closed:
        if is_blank:
            last_block.closed = True
            return
        if kind == "table" and len(last_block.lines) >= 2 and is_table_separator_row(line):
            header_line, header_page = last_block.lines.pop(), last_block.pages.pop()
            start_block(section, "table", header_line, header_page)
            last_block = section.blocks[-1]
    continues_block = (
        last_block is not None
        and not last_block.closed
        and last_block.kind == kind
        and (
            kind == "table"
            or last_block.pages[-1] == page_no
            or continues_across_page(last_block, line)
        )
    )
    if continues_block and last_block.pages[-1] != page_no:
        drop_trailing_blank_lines(last_block)
    if continues_block:
        last_block.lines.append(line.rstrip())
        last_block.pages.append(page_no)
    elif not is_blank:
        start_block(section, kind, line, page_no)


def is_boundary_line(stripped: str) -> bool:
    return not stripped or stripped.startswith("|") or stripped.endswith(BOUNDARY_ENDINGS)


def extend_wrapped_title(section: Section, stack: list[HeadingEntry], stripped: str) -> bool:
    if not section.dropped_heading or section.blocks or not stack:
        return False
    if not WHOLE_LINE_BOLD.match(stripped):
        return False
    title = f"{stack[-1].title} {stripped.strip('*_ ')}"
    stack[-1] = replace(stack[-1], title=title)
    section.titles[-1] = title
    section.dropped_heading = title
    return True


def is_parent_of(section: Section, following: Section | None) -> bool:
    return (
        following is not None
        and len(following.titles) > len(section.titles)
        and following.titles[: len(section.titles)] == section.titles
    )


def keep_empty_leaf_headings(sections: list[Section]) -> None:
    for index, section in enumerate(sections):
        following = sections[index + 1] if index + 1 < len(sections) else None
        if section.body or not section.dropped_heading or is_parent_of(section, following):
            continue
        start_block(section, "text", section.dropped_heading, section.heading_page)


def parse_sections(
    pages: list[PageRecord], doc_type: str | None, chunk_config: ChunkConfig
) -> list[Section]:
    sections = [Section(titles=[], module_no=None)]
    stack: list[HeadingEntry] = []
    tag_levels: dict[HeadingTag, int] = {}
    after_boundary = True
    for page in pages:
        for line in page.text.splitlines():
            stripped = line.strip()
            heading = None
            if not stripped.startswith("|"):
                heading = detect_heading(stripped, doc_type, after_boundary, chunk_config)
            after_boundary = heading is not None or is_boundary_line(stripped)
            if heading is None and extend_wrapped_title(sections[-1], stack, stripped):
                continue
            if heading is not None:
                push_heading(stack, heading, tag_levels)
                titles = [entry.title for entry in stack]
                section = Section(titles=titles, module_no=find_module_no(titles, doc_type))
                sections.append(section)
                if not heading.keep_line:
                    section.dropped_heading = heading.title
                    section.heading_page = page.page_no
                    continue
            add_line(sections[-1], line, page.page_no)
    keep_empty_leaf_headings(sections)
    return [section for section in sections if section.body]
