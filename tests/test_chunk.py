from itertools import pairwise
from pathlib import Path

import pytest

from src.config import ChunkConfig, Settings, load_settings
from src.errors import ChunkError
from src.ingest.chunk import ChunkRecord, chunk_document
from src.ingest.classify import DocClassification
from src.ingest.extract import PageRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TABLE_HEADER = "| Roll | Name | Marks |"
TABLE_SEPARATOR = "|---|---|---|"


def count_words(text: str) -> int:
    return len(text.split())


@pytest.fixture(scope="module")
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


@pytest.fixture(scope="module")
def small_settings(settings: Settings) -> Settings:
    small_chunk = ChunkConfig(
        max_tokens=40, min_tokens=10, overlap_tokens=8, max_heading_words=10, short_title_words=8
    )
    return settings.model_copy(update={"chunk": small_chunk})


@pytest.fixture(scope="module")
def no_merge_settings(settings: Settings) -> Settings:
    no_merge_chunk = ChunkConfig(
        max_tokens=400, min_tokens=1, overlap_tokens=50, max_heading_words=10, short_title_words=8
    )
    return settings.model_copy(update={"chunk": no_merge_chunk})


def page(text: str, page_no: int, source: str = "text", conf: float = 1.0) -> PageRecord:
    return PageRecord(
        page_no=page_no,
        text=text,
        source=source,
        extract_conf=conf,
        min_digit_conf=conf,
        ocr_reasons=[],
    )


def classification(doc_type: str | None, course_code: str | None = None) -> DocClassification:
    return DocClassification(
        doc_type=doc_type,
        doc_type_conf=1.0,
        method="manual",
        needs_review=False,
        course_code=course_code,
        warnings=[],
    )


def run_chunker(
    pages: list[PageRecord], settings: Settings, doc_type: str | None = "rules"
) -> list[ChunkRecord]:
    return chunk_document(
        "doc-1", "Test Doc", pages, classification(doc_type), count_words, settings
    )


def long_sentences(word: str, sentence_count: int) -> str:
    return " ".join(
        f"{word} sentence number {n} has some words in it." for n in range(sentence_count)
    )


def table_lines(row_count: int) -> list[str]:
    rows = [f"| 21BCE{n:04d} | Student {n} | {n % 100} |" for n in range(row_count)]
    return [TABLE_HEADER, TABLE_SEPARATOR, *rows]


def test_no_chunk_over_max_tokens(small_settings: Settings) -> None:
    giant_word = "x" * 500
    text = "\n".join(
        [
            "# Rules",
            "## 1 Long section",
            long_sentences("Rule", 30),
            "",
            " ".join(["word"] * 200),
            "",
            giant_word,
            *table_lines(30),
        ]
    )
    chunks = run_chunker([page(text, 1)], small_settings)
    assert len(chunks) > 5
    assert all(count_words(chunk.text) <= small_settings.chunk.max_tokens for chunk in chunks)


def test_table_header_in_every_table_chunk(small_settings: Settings) -> None:
    lines = table_lines(40)
    text = "\n".join(["# Results", *lines])
    chunks = run_chunker([page(text, 1)], small_settings)
    table_chunks = [chunk for chunk in chunks if "21BCE" in chunk.text]
    assert len(table_chunks) > 1
    for chunk in table_chunks:
        assert TABLE_HEADER in chunk.text
        assert TABLE_SEPARATOR in chunk.text
    for row in lines[2:]:
        assert any(row in chunk.text.splitlines() for chunk in table_chunks)


def grade_table_lines(row_count: int) -> list[str]:
    rows = [f"| G{n} | {n} |" for n in range(row_count)]
    return ["| Grade | Points |", "|---|---|", *rows]


@pytest.mark.parametrize("gap", ["\n\n", "\n"])
def test_two_tables_keep_their_own_headers(small_settings: Settings, gap: str) -> None:
    text = "# Results\n" + "\n".join(table_lines(20)) + gap + "\n".join(grade_table_lines(20))
    chunks = run_chunker([page(text, 1)], small_settings)
    for chunk in chunks:
        if "21BCE" in chunk.text:
            assert TABLE_HEADER in chunk.text
        if "| G" in chunk.text:
            assert "| Grade | Points |" in chunk.text
            assert TABLE_HEADER not in chunk.text.split("| Grade | Points |")[-1]
    grade_rows = grade_table_lines(20)[2:]
    assert all(any(row in chunk.text.splitlines() for chunk in chunks) for row in grade_rows)


def test_wide_table_header_stays_under_max(small_settings: Settings) -> None:
    header = "| " + " | ".join(f"col{n}" for n in range(60)) + " |"
    text = "\n".join(["# Results", header, "|---|", "| a | b |"])
    chunks = run_chunker([page(text, 1)], small_settings)
    assert all(count_words(chunk.text) <= small_settings.chunk.max_tokens for chunk in chunks)


def test_oversized_row_keeps_header(small_settings: Settings) -> None:
    huge_row = "| 21BCE0001 | " + " ".join(["remark"] * 80) + " | 9 |"
    text = "\n".join(["# Results", TABLE_HEADER, TABLE_SEPARATOR, huge_row])
    chunks = run_chunker([page(text, 1)], small_settings)
    assert len(chunks) > 1
    assert all(chunk.text.count(TABLE_HEADER) == 1 for chunk in chunks)
    assert all(count_words(chunk.text) <= small_settings.chunk.max_tokens for chunk in chunks)


def test_page_range_correct(settings: Settings, small_settings: Settings) -> None:
    pages = [
        page("# Rules\n## 1 Scope\n" + long_sentences("Scope", 6), 1),
        page("## 2 Attendance\nAttendance starts here.", 2),
        page("Attendance continues on the next page.", 3),
    ]
    chunks = run_chunker(pages, settings)
    attendance = next(chunk for chunk in chunks if chunk.heading_path.endswith("2 Attendance"))
    assert (attendance.page_start, attendance.page_end) == (2, 3)
    long_pages = [page("# Rules\n## 5 Fees\n" + long_sentences("Fee", 8), 4)]
    long_pages.append(page(long_sentences("Refund", 8), 5))
    split_chunks = run_chunker(long_pages, small_settings)
    assert split_chunks[0].page_start == 4
    assert split_chunks[-1].page_end == 5
    for chunk in split_chunks:
        expected_pages = {4} if "Fee sentence" in chunk.text else set()
        expected_pages |= {5} if "Refund sentence" in chunk.text else set()
        assert set(range(chunk.page_start, chunk.page_end + 1)) == expected_pages


def test_same_input_gives_same_ids(small_settings: Settings) -> None:
    text = "# Rules\n## 1 Scope\n" + long_sentences("Scope", 20)
    first = run_chunker([page(text, 1)], small_settings)
    second = run_chunker([page(text, 1)], small_settings)
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert len({chunk.chunk_id for chunk in first}) == len(first)
    other_doc = chunk_document(
        "doc-2", "Test Doc", [page(text, 1)], classification("rules"), count_words, small_settings
    )
    assert first[0].chunk_id != other_doc[0].chunk_id


def test_text_starts_with_heading_path(no_merge_settings: Settings) -> None:
    text = (FIXTURES / "docs" / "academic_regulations_2024.md").read_text(encoding="utf-8")
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    paths = [chunk.heading_path for chunk in chunks]
    assert "Academic Regulations 2024 > 3.2 Attendance requirement" in paths
    for chunk in chunks:
        assert chunk.text.startswith(chunk.heading_path + "\n\n")
        assert chunk.doc_type == "rules"
        assert chunk.is_latest
        assert chunk.applies_to_batch == "all"


def test_numbered_clauses_nest_under_markdown_heading(settings: Settings) -> None:
    text = "# Academic Rules\n3.2 Attendance\nStudents must attend.\n3.2.1 Medical leave\nAllowed."
    chunks = run_chunker([page(text, 1)], settings)
    paths = [chunk.heading_path for chunk in chunks]
    assert "Academic Rules > 3.2 Attendance" in paths
    assert "Academic Rules > 3.2 Attendance > 3.2.1 Medical leave" in paths


def test_plain_clause_follows_numbering_not_markdown_level(no_merge_settings: Settings) -> None:
    text = "# Regs\n## 3.2 Attendance\nMust attend.\n4 Eligibility\nNot eligible.\n## 5 Fees\nPay."
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    paths = [chunk.heading_path for chunk in chunks]
    assert paths == ["Regs > 3.2 Attendance", "Regs > 4 Eligibility", "Regs > 5 Fees"]


def test_wrapped_line_starting_with_number_is_not_a_heading(
    no_merge_settings: Settings,
) -> None:
    text = "# Regs\n## 3 Attendance\nA student must attend at least\n75 percent of classes."
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    assert [chunk.heading_path for chunk in chunks] == ["Regs > 3 Attendance"]
    assert "75 percent of classes." in chunks[0].text


def test_bold_numbered_clause_is_a_heading(no_merge_settings: Settings) -> None:
    text = "# Regs\n**9.4 Grading System**\nGrades given.\n**9.10 Calculation of GPA**\nWeighted."
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    paths = [chunk.heading_path for chunk in chunks]
    assert paths == ["Regs > 9.4 Grading System", "Regs > 9.10 Calculation of GPA"]


def test_bold_clause_with_dot_is_a_heading(no_merge_settings: Settings) -> None:
    text = "# Regs\n**9 Exams**\nWrite them.\nSome body text\n**10. Audit**\nAudit rules."
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    assert [chunk.heading_path for chunk in chunks] == ["Regs > 9 Exams", "Regs > 10. Audit"]


def test_bold_list_item_keeps_parent_clause(no_merge_settings: Settings) -> None:
    text = (
        "**9 Eval**\nIntro.\n**9.3 Elig**\nRules.\n**1. Shortage**\nLow.\n**9.4 Grading**\nGrades."
    )
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    paths = [chunk.heading_path for chunk in chunks]
    assert "9 Eval > 9.3 Elig > 1. Shortage" in paths
    assert paths[-1] == "9 Eval > 9.4 Grading"


def test_bold_list_items_without_body_are_kept(settings: Settings) -> None:
    text = (
        "**9.3 Elig**\nReasons below.\n**1. Shortage of attendance**\n**2. Acts of indiscipline**"
    )
    text += "\n**10. A**\n**10.1 B**\nBody of B."
    chunks = run_chunker([page(text, 1)], settings)
    joined = " ".join(chunk.text for chunk in chunks)
    assert "Shortage of attendance" in joined.replace("> 1. Shortage", "")
    assert "Acts of indiscipline" in joined.replace("> 2. Acts", "")
    assert all(chunk.heading_path != "10. A" for chunk in chunks)


def test_wrapped_bold_heading_joins_title(no_merge_settings: Settings) -> None:
    text = (
        "**6.3.6 Work**\nOutcomes.\n**2. Peer-reviewed conferences with Scopus**\n**publications**"
    )
    text += "\nBody.\n**3. Utility Patent published**\nPatent body."
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    paths = [chunk.heading_path for chunk in chunks]
    assert "6.3.6 Work > 2. Peer-reviewed conferences with Scopus publications" in paths
    assert all("**publications**" not in chunk.text for chunk in chunks)


def test_long_markdown_heading_is_body_text(no_merge_settings: Settings) -> None:
    cell = "# Applicable Institutes: Partner Universities and Top 500 QS Rank / Times Higher"
    text = f"# Regs\n**16 Transfer**\nIntro.\n{cell}\n**17 Break of Study**\nBreak rules."
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    paths = [chunk.heading_path for chunk in chunks]
    assert paths == ["Regs > 16 Transfer", "Regs > 17 Break of Study"]
    assert "Partner Universities" in chunks[0].text


def test_bold_clause_is_never_list_item_of_plain_clause(no_merge_settings: Settings) -> None:
    text = (
        "**16. Transfer**\nIntro.\n\n21 Credits (exclusive of project)\n**17. Equivalence**\nRules."
    )
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    assert chunks[-1].heading_path == "17. Equivalence"


def test_no_chunk_is_only_its_heading(small_settings: Settings) -> None:
    text = "**1. Big**\n" + long_sentences("Big", 12) + "\n**2. Next**\n" + "Short text."
    chunks = run_chunker([page(text, 1)], small_settings)
    for chunk in chunks:
        body = chunk.text.removeprefix(chunk.heading_path).strip()
        assert body
        assert "**" not in body


def test_plain_numbered_list_item_is_not_a_heading(no_merge_settings: Settings) -> None:
    text = (
        "# Regs\n## 10 Audit\nSubject to the following conditions.\n1. A B.Tech student can audit."
    )
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    assert [chunk.heading_path for chunk in chunks] == ["Regs > 10 Audit"]


def test_lowercase_after_number_is_not_a_heading(no_merge_settings: Settings) -> None:
    text = (
        "# Regs\n## 2 Scope\nThe complete Academic Regulations Version\n\n2.0 was approved in 2012."
    )
    chunks = run_chunker([page(text, 1)], no_merge_settings)
    assert [chunk.heading_path for chunk in chunks] == ["Regs > 2 Scope"]


def test_sentence_across_page_break_is_not_cut(small_settings: Settings) -> None:
    first = "# Rules\n" + long_sentences("Rule", 6) + " For each course"
    second = "registered the points are multiplied. " + long_sentences("Tail", 3)
    chunks = run_chunker([page(first, 1), page(second, 2)], small_settings)
    assert not any(chunk.text.endswith("For each course") for chunk in chunks)
    joined = next(chunk for chunk in chunks if "For each course" in chunk.text)
    assert "For each course registered" in " ".join(joined.text.split())
    assert joined.page_start == 1
    assert joined.page_end == 2


def test_split_leaves_no_tiny_tail(small_settings: Settings) -> None:
    text = "# Rules\n" + long_sentences("Rule", 9) + "\n\nShort closing paragraph."
    chunks = run_chunker([page(text, 1)], small_settings)
    closing = next(chunk for chunk in chunks if "Short closing paragraph." in chunk.text)
    assert count_words(closing.text) >= small_settings.chunk.min_tokens


def test_small_siblings_merge(settings: Settings) -> None:
    text = "# Rules\n## 1 Scope\nShort.\n## 2 Terms\nAlso short.\n## 3 Notes\nTiny."
    chunks = run_chunker([page(text, 1)], settings)
    assert len(chunks) == 1
    assert "2 Terms" in chunks[0].text
    assert "Tiny." in chunks[0].text


def test_syllabus_sets_module_no(settings: Settings) -> None:
    text = (FIXTURES / "docs" / "BCSE303L_os.md").read_text(encoding="utf-8")
    text += "\nModule 2: Processes\nProcess states and scheduling."
    chunks = chunk_document(
        "os", "OS", [page(text, 1)], classification("syllabus", "BCSE303L"), count_words, settings
    )
    module_chunks = {chunk.module_no: chunk for chunk in chunks if chunk.module_no is not None}
    assert set(module_chunks) == {1, 2}
    assert "system calls" in module_chunks[1].text
    assert "scheduling" in module_chunks[2].text
    assert module_chunks[2].heading_path == "BCSE303L Operating Systems > Module 2: Processes"
    assert all(chunk.course_code == "BCSE303L" for chunk in chunks)


def test_pyq_splits_per_question(settings: Settings) -> None:
    text = (FIXTURES / "docs" / "fat_2023_dbms.md").read_text(encoding="utf-8")
    chunks = run_chunker([page(text, 1)], settings, doc_type="pyq")
    question_chunks = [chunk for chunk in chunks if chunk.heading_path in {"Q1", "Q2"}]
    assert len(question_chunks) == 2
    assert "normalization" in question_chunks[0].text
    assert "second highest salary" in question_chunks[1].text


def test_split_chunks_overlap(small_settings: Settings) -> None:
    text = "# Rules\n" + " ".join(f"w{n}" for n in range(120))
    chunks = run_chunker([page(text, 1)], small_settings)
    assert len(chunks) > 2
    for previous, current in pairwise(chunks):
        previous_words = set(previous.text.split()[2:])
        current_words = set(current.text.split()[2:])
        assert previous_words & current_words


def test_ocr_page_without_headings_uses_doc_title(settings: Settings) -> None:
    scanned = page("Scanned notice text without any heading lines.", 1, source="ocr", conf=0.8)
    chunks = run_chunker([scanned], settings, doc_type=None)
    assert len(chunks) == 1
    assert chunks[0].heading_path == "Test Doc"
    assert chunks[0].source == "ocr"
    assert chunks[0].extract_conf == 0.8


def test_page_still_needing_ocr_raises(settings: Settings) -> None:
    unready = PageRecord(
        page_no=1, text="", source="ocr", extract_conf=None, min_digit_conf=None, ocr_reasons=["x"]
    )
    with pytest.raises(ChunkError):
        run_chunker([unready], settings)
