import json
from datetime import date
from typing import Any, Literal

from src.llm.client import ChatMessage
from src.retrieve.search import SearchResult
from src.rules.store import RuleRow

OUT_OF_SCOPE = (
    "I answer questions about courses, college rules, the academic calendar, PYQs, "
    "and your marks and grades. For subject doubts, ask your faculty."
)
NO_INFO = "I could not find this in the college documents."
CANT_ANSWER = "Something went wrong while answering. Please try again."
RELATIVE_GRADE = (
    "This course uses relative grading. The grade depends on the whole class's marks, "
    "so it can't be predicted."
)
RECORDED_GRADE = (
    "Recorded grade in {course_code} ({semester}): {grade}. This course is already graded."
)
NOT_ENROLLED = "You are not registered for {course_name} ({course_code})."
NOT_ENROLLED_ADMIN = "Student {student_id} is not registered for {course_name} ({course_code})."
NOT_YOUR_DATA = "You can only see your own marks and grades."
STUDENT_NOT_FOUND = "No student with id {student_id}."
ASK_WHICH_STUDENT = "Which student do you mean? Give the student id."
ASK_WHICH_EXAM = "Which exam do you mean? For example CAT1."
EXAM_NOT_FOUND = "No exam named {exam_name} in {course_name} ({course_code})."
CLASS_NOT_FOUND = "No class named {class_name}."
CLASS_AMBIGUOUS = "More than one class is named {class_name}. Ask for the whole course instead."
NO_CLASS_STUDENTS = "No student is registered for {course_name} ({course_code}) in this group."
RULE_MISSING = "I can't compute this. The rule was not found in the college documents."
ATTENDANCE_CAVEAT = "Attendance is not checked yet."
SCAN_WARNING = "Part of this answer comes from a scanned page. Please check the PDF."
WarningKey = Literal["scan_warning", "attendance_not_checked"]
WARNING_TEXTS: dict[WarningKey, str] = {
    "scan_warning": SCAN_WARNING,
    "attendance_not_checked": ATTENDANCE_CAVEAT,
}
ASK_COURSE = "Did you mean {course_name} ({course_code})?"
ASK_WHICH_COURSE = "Which course do you mean?"
CONCEPT_LOCATION = (
    "I don't explain subject topics. For subject doubts, ask your faculty. "
    "This topic appears in:\n{locations}"
)

ANSWER_SYSTEM = (
    "You answer student questions about college documents.\n"
    "Use only the text inside the supplied chunks. Do not use outside knowledge.\n"
    "Do not explain subject concepts. Do not do arithmetic beyond copying numbers.\n"
    "concept_question: true when the student asks what a subject topic is, or asks to "
    "explain, define or describe it (for example 'What is deadlock?'). Then cite the chunks "
    "where the topic appears and leave the answer short. false for questions about college "
    "rules, dates, courses, modules or papers.\n"
    "Chunks are listed newest first with their ingested date. When two chunks disagree, "
    "use the newer one and cite it.\n"
    "Cite the chunk_id of every chunk you used in cited_chunk_ids.\n"
    "Cite only chunk_ids that appear in the supplied chunks.\n"
    "Never write a chunk_id or the word chunk in answer. Say 'the college documents' for "
    "the source.\n"
    "Reply with JSON only: "
    '{"answer": "<answer text>", "cited_chunk_ids": ["<chunk_id>", ...], '
    '"concept_question": <true or false>}'
)

DATA_SYSTEM = (
    "\nComputed results hold the student's marks and recorded grades from the student "
    "records. State them in plain words. Copy every number exactly. Never "
    "calculate, round or predict anything that is not given.\n"
    "A score of null means the exam has not been held yet. A score of 0 means the student "
    "scored zero.\n"
    "status: graded gives the recorded grade of a finished course. State it as given; "
    "do not say whether it is a pass.\n"
    "Computed results need no chunk_id. Cite chunk_ids only for chunk text you used.\n"
    "Never write a chunk_id or the word chunk in answer."
)

CALC_RULES = (
    "You answer a student's pass or grade question for one course.\n"
    "Use only the supplied chunks and the student's marks. Do not use outside knowledge.\n"
    "Find the pass rule, the weightage and the grade rule in the chunks. Never guess a rule "
    "or a number that is not in the chunks.\n"
    "Chunks are listed newest first with their ingested date. When two chunks disagree, "
    "use the newer one and cite it.\n"
    "Rule rows, when present, are authoritative: they were read from the college documents "
    "and carry the page and chunk_id of their source. When a row and a chunk give different "
    "values for the same rule, use the row. Name the source used (document page) in answer, "
    "and put the row's chunk_id only in cited_chunk_ids, never in answer. A rule with no "
    "row may come from the chunks.\n"
    "Marks lines: 'not held yet' means the exam has not happened, it is not zero. "
    "'(scored zero)' means the student scored 0. 'cancelled' means the exam was cancelled.\n"
    "Computed results, when present, hold recorded grades from the student records. State "
    "them as given. Do not recompute them.\n"
    "Do the math step by step. Put every step in steps: a short label, the expression with "
    "the numbers, and the result. Then state the outcome in answer.\n"
    "An expression holds only numbers, + - * /, parentheses and the comparisons <, <=, >, "
    ">=. Write * for times. No words, units, % signs or = inside an expression.\n"
    "An arithmetic step's result is the number it gives, with at most two decimals. A "
    "comparison step's result is true or false. Code checks every step.\n"
    "Total so far, in this order:\n"
    "1. Scale each held exam: score / max marks * that exam's weightage from the chunks, "
    "for example '27.5 / 50 * 15' with result 8.25. Never add raw scores; exams have "
    "different max marks.\n"
    "2. Add the scaled scores to get the total so far.\n"
    "3. An exam not held yet adds nothing now. Its full weightage is what it can still add.\n"
    "Grade prediction: compare the total with the cutoffs from the chunks, for example "
    "'70 <= 72.4 < 80' with result true.\n"
    "The answer must follow from the comparison steps.\n"
    "rule_found: false when the chunks do not hold the rule the math needs. Then leave steps "
    "empty and do not guess.\n"
    "grading_type: absolute or relative when the chunks say how this course is graded, "
    "else unknown.\n"
    "Relative grading: never predict a grade. Answer only whether the student can pass.\n"
    "Unknown grading type: give both cases, absolute and relative.\n"
    "Do not explain subject concepts.\n"
    "Cite the chunk_id of every chunk you used. Cite only chunk_ids that appear in the "
    "supplied chunks.\n"
)

CALC_REPLY_FIELDS = (
    '"answer": "<answer text>", "cited_chunk_ids": ["<chunk_id>", ...], '
    '"rule_found": <true or false>, "grading_type": "<absolute, relative or unknown>", '
    '"steps": [{"label": "<text>", "expression": "<text>", "result": "<text>"}, ...]'
)

CALC_SYSTEM = CALC_RULES + "Reply with JSON only: {" + CALC_REPLY_FIELDS + "}"

PASS_RULES = (
    "Pass check, after the total:\n"
    "4. Compare the total with the pass mark from the chunks in a step, for example "
    "'17.7 >= 50' with result false. Check every minimum the chunks set the same way.\n"
    "5. For an exam not held yet: needed = (pass mark - total so far) / that exam's "
    "weightage * that exam's max marks, as one step, for example '(50 - 17.7) / 40 * 100' "
    "with result 80.75.\n"
    "6. Then take the higher of that and the exam's minimum from the chunks (for example "
    "FAT 40%). Write the minimum as a step, for example '40 / 100 * 100' with result 40, "
    "and compare the two in a step.\n"
    "total_so_far: the result of the step that gives the total. pass_mark: the pass mark "
    "from the chunks. needed_exam, needed_score and needed_max: the exam not held yet, the "
    "higher score from 6 (a step's result) and that exam's max marks; null when every exam "
    "is held.\n"
    "outcome: can_pass when an exam is not held yet and needed_score is at most needed_max, "
    "cannot_pass when it is above. passed or failed when every exam is held.\n"
    "Code writes the pass sentence from these fields. In answer, write the grade part when "
    "the question also asks for a grade, else one short line.\n"
    "rule_found false: set these fields to null.\n"
)

PASS_SYSTEM = (
    CALC_RULES
    + PASS_RULES
    + "Reply with JSON only: {"
    + CALC_REPLY_FIELDS
    + ', "total_so_far": <number or null>, "pass_mark": <number or null>, '
    '"outcome": "<can_pass, cannot_pass, passed or failed>" or null, '
    '"needed_exam": "<exam name>" or null, "needed_score": <number or null>, '
    '"needed_max": <number or null>}'
)

PassOutcome = Literal["can_pass", "cannot_pass", "passed", "failed"]
PASS_SENTENCES: dict[PassOutcome, str] = {
    "can_pass": (
        "Yes, you can still pass if you score at least {needed_score} / {needed_max} "
        "in the {needed_exam}."
    ),
    "cannot_pass": (
        "No, you can't pass now. You would need {needed_score} / {needed_max} in the "
        "{needed_exam}, which is above its maximum."
    ),
    "passed": "Yes, you have passed. Your total is {total_so_far} and the pass mark is "
    "{pass_mark}.",
    "failed": "No, you have not passed. Your total is {total_so_far} and the pass mark is "
    "{pass_mark}.",
}
PASS_SENTENCES_ADMIN: dict[PassOutcome, str] = {
    "can_pass": (
        "Yes, {student_id} can still pass with at least {needed_score} / {needed_max} "
        "in the {needed_exam}."
    ),
    "cannot_pass": (
        "No, {student_id} can't pass now. {student_id} would need {needed_score} / "
        "{needed_max} in the {needed_exam}, which is above its maximum."
    ),
    "passed": "Yes, {student_id} has passed. The total is {total_so_far} and the pass mark "
    "is {pass_mark}.",
    "failed": "No, {student_id} has not passed. The total is {total_so_far} and the pass "
    "mark is {pass_mark}.",
}

CLASS_SYSTEM = (
    "You answer an admin's question about one exam's marks for a group of students.\n"
    "Use only the supplied marks lines. Do not use outside knowledge.\n"
    "Marks lines: 'not held yet' means no score is recorded, it is not zero. Leave those "
    "students out of an average, a highest or a lowest score, and say how many were left out. "
    "'(scored zero)' means the student scored 0 and counts as 0. 'cancelled' means the exam "
    "was cancelled: say so and do no math.\n"
    "A pass mark, weightage or grade cutoff is never given here. If the question needs one, "
    "do no math and say the rule is not available.\n"
    "In answer, state the course, the exam, the semester and how many students the result "
    "uses.\n"
    "Do the math step by step. Put every step in steps: a short label, the expression with "
    "the numbers, and the result. Then state the outcome in answer.\n"
    "Reply with JSON only: "
    '{"answer": "<answer text>", '
    '"steps": [{"label": "<text>", "expression": "<text>", "result": "<text>"}, ...]}'
)

CITATION_RETRY = (
    "Your last reply was rejected: {reason}. "
    "Reply again with the full JSON only, fix every steps and total field the reason names, "
    "and cite the chunk_id of each chunk you used in cited_chunk_ids only, never inside "
    "answer. Cite only these chunk_ids: {allowed_ids}."
)


CHUNK_CLOSE_TAG = "</chunk>"
ESCAPED_CHUNK_CLOSE_TAG = "&lt;/chunk&gt;"


def newest_first(chunks: list[SearchResult]) -> list[SearchResult]:
    return sorted(chunks, key=lambda chunk: chunk.ingested_at or "", reverse=True)


def format_chunk(chunk: SearchResult) -> str:
    source = chunk.file_name or chunk.doc_id
    body = chunk.text.replace(CHUNK_CLOSE_TAG, ESCAPED_CHUNK_CLOSE_TAG)
    ingested = chunk.ingested_at or "unknown"
    return (
        f"<chunk chunk_id={chunk.chunk_id!r} source={source!r} "
        f"pages={chunk.page_start}-{chunk.page_end} heading={chunk.heading_path!r} "
        f"ingested={ingested!r}>\n"
        f"{body}\n{CHUNK_CLOSE_TAG}"
    )


def marks_block(marks_texts: list[str]) -> str:
    if not marks_texts:
        return ""
    return "\n\nStudent marks:\n" + "\n\n".join(marks_texts)


def rule_line(row: RuleRow) -> str:
    unit = f" {row.unit}" if row.unit else ""
    exam = row.exam_name or "-"
    scope = row.course_code or "all courses"
    return (
        f"- {row.rule_type} | exam: {exam} | value: {row.value}{unit} | applies to: {scope} | "
        f"page {row.page} | chunk_id {row.source_chunk_id!r} | ingested {row.ingested_at}"
    )


def rules_block(rules: list[RuleRow]) -> str:
    if not rules:
        return ""
    return "\n\nRule rows (authoritative):\n" + "\n".join(rule_line(row) for row in rules)


def answer_user_prompt(
    question: str,
    chunks: list[SearchResult],
    today: date,
    facts: list[dict[str, Any]],
    marks_texts: list[str] | None = None,
    rules: list[RuleRow] | None = None,
) -> str:
    chunk_block = "\n\n".join(format_chunk(chunk) for chunk in newest_first(chunks)) or "none"
    data_block = f"\n\nComputed results:\n{json.dumps(facts, indent=1)}" if facts else ""
    return (
        f"Today's date: {today.isoformat()}\n\nChunks:\n{chunk_block}"
        f"{rules_block(rules or [])}{marks_block(marks_texts or [])}{data_block}"
        f"\n\nQuestion: {question}"
    )


def calc_messages(
    question: str,
    chunks: list[SearchResult],
    today: date,
    facts: list[dict[str, Any]],
    marks_texts: list[str],
    pass_question: bool,
    rules: list[RuleRow] | None = None,
) -> list[ChatMessage]:
    user = answer_user_prompt(question, chunks, today, facts, marks_texts, rules)
    return [
        ChatMessage(role="system", content=PASS_SYSTEM if pass_question else CALC_SYSTEM),
        ChatMessage(role="user", content=user),
    ]


def answer_messages(
    question: str,
    chunks: list[SearchResult],
    today: date,
    facts: list[dict[str, Any]] | None = None,
) -> list[ChatMessage]:
    facts = facts or []
    system = ANSWER_SYSTEM + DATA_SYSTEM if facts else ANSWER_SYSTEM
    return [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=answer_user_prompt(question, chunks, today, facts)),
    ]


def class_messages(question: str, marks_text: str, today: date) -> list[ChatMessage]:
    user = (
        f"Today's date: {today.isoformat()}\n\nClass marks:\n{marks_text}\n\nQuestion: {question}"
    )
    return [
        ChatMessage(role="system", content=CLASS_SYSTEM),
        ChatMessage(role="user", content=user),
    ]


def citation_retry_message(reason: str, allowed_ids: list[str]) -> ChatMessage:
    return ChatMessage(
        role="user",
        content=CITATION_RETRY.format(reason=reason, allowed_ids=", ".join(allowed_ids)),
    )
