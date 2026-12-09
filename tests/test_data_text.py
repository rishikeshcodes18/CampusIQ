from src.data.tools import MarkRow
from src.llm.data_text import mark_line, marks_facts_text, marks_text


def make_mark(
    exam_name: str,
    score: float | None,
    status: str = "held",
    max_marks: float = 50.0,
) -> MarkRow:
    return MarkRow(
        exam_id=1,
        exam_name=exam_name,
        max_marks=max_marks,
        status=status,
        score=score,
        has_mark_row=True,
    )


def test_null_score_is_not_held_yet() -> None:
    assert mark_line(make_mark("FAT", None, status="scheduled")) == "FAT: not held yet"


def test_zero_score_is_scored_zero() -> None:
    assert mark_line(make_mark("CAT1", 0.0)) == "CAT1: 0 / 50 (scored zero)"


def test_null_and_zero_give_different_lines() -> None:
    not_held = mark_line(make_mark("CAT1", None, status="scheduled"))
    assert not_held != mark_line(make_mark("CAT1", 0.0))


def test_cancelled_exam() -> None:
    assert mark_line(make_mark("CAT2", None, status="cancelled")) == "CAT2: cancelled"
    assert mark_line(make_mark("CAT2", 12.0, status="cancelled")) == "CAT2: cancelled"


def test_normal_score_formats_numbers() -> None:
    assert mark_line(make_mark("CAT1", 37.5)) == "CAT1: 37.5 / 50"
    assert mark_line(make_mark("DA1", 8.0, max_marks=10.0)) == "DA1: 8 / 10"


def test_none_never_reaches_text() -> None:
    marks = [
        make_mark("CAT1", 0.0),
        make_mark("CAT2", None, status="cancelled"),
        make_mark("DA1", 7.0, max_marks=10.0),
        make_mark("FAT", None, status="scheduled", max_marks=100.0),
    ]
    text = marks_text(marks)
    assert "None" not in text
    assert text.splitlines() == [
        "CAT1: 0 / 50 (scored zero)",
        "CAT2: cancelled",
        "DA1: 7 / 10",
        "FAT: not held yet",
    ]


def test_empty_marks_give_empty_text() -> None:
    assert marks_text([]) == ""


def test_marks_facts_text_lists_every_exam() -> None:
    rows = [
        {"exam_name": "CAT1", "max_marks": 50.0, "status": "held", "score": 29.5},
        {"exam_name": "DA", "max_marks": 30.0, "status": "held", "score": 0.0},
        {"exam_name": "FAT", "max_marks": 100.0, "status": "held", "score": None},
    ]
    assert marks_facts_text("BCSE302L", rows).splitlines() == [
        "Marks in BCSE302L:",
        "- CAT1: 29.5 / 50",
        "- DA: 0 / 30 (scored zero)",
        "- FAT: not held yet",
    ]


def test_marks_facts_text_names_the_student_when_given() -> None:
    rows = [{"exam_name": "CAT1", "max_marks": 50.0, "status": "held", "score": 3.0}]
    assert (
        marks_facts_text("BCSE302L", rows, "S003").splitlines()[0] == "Marks of S003 in BCSE302L:"
    )
