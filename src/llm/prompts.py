from datetime import date

from src.llm.client import ChatMessage
from src.retrieve.search import SearchResult

OUT_OF_SCOPE = (
    "I answer questions about courses, college rules, the academic calendar, PYQs, "
    "and your marks and grades. For subject doubts, ask your faculty."
)
NO_INFO = "I could not find this in the college documents."
CANT_ANSWER = "Something went wrong while answering. Please try again."
RELATIVE_GRADE = (
    "This course uses relative grading. The grade depends on the whole class, "
    "so it can't be predicted."
)
NOT_ENROLLED = "You are not registered for {course_name} ({course_code})."
RULE_MISSING = "I can't compute this. The rule was not found in the approved documents."
CANNOT_REACH = "Even full marks in the remaining exams would not reach the pass mark."
ATTENDANCE_CAVEAT = "Attendance is not checked yet."
SCAN_WARNING = "Part of this answer comes from a scanned page. Please check the PDF."
ASK_COURSE = "Did you mean {course_name} ({course_code})?"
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
    "Cite the chunk_id of every chunk you used in cited_chunk_ids.\n"
    "Cite only chunk_ids that appear in the supplied chunks.\n"
    "Reply with JSON only: "
    '{"answer": "<answer text>", "cited_chunk_ids": ["<chunk_id>", ...], '
    '"concept_question": <true or false>}'
)

CITATION_RETRY = (
    "Your last reply was rejected: {reason}. "
    "Reply again with JSON only. Cite only these chunk_ids: {allowed_ids}."
)


CHUNK_CLOSE_TAG = "</chunk>"
ESCAPED_CHUNK_CLOSE_TAG = "&lt;/chunk&gt;"


def format_chunk(chunk: SearchResult) -> str:
    source = chunk.file_name or chunk.doc_id
    body = chunk.text.replace(CHUNK_CLOSE_TAG, ESCAPED_CHUNK_CLOSE_TAG)
    return (
        f"<chunk chunk_id={chunk.chunk_id!r} source={source!r} "
        f"pages={chunk.page_start}-{chunk.page_end} heading={chunk.heading_path!r}>\n"
        f"{body}\n{CHUNK_CLOSE_TAG}"
    )


def answer_user_prompt(question: str, chunks: list[SearchResult], today: date) -> str:
    chunk_block = "\n\n".join(format_chunk(chunk) for chunk in chunks)
    return f"Today's date: {today.isoformat()}\n\nChunks:\n{chunk_block}\n\nQuestion: {question}"


def answer_messages(question: str, chunks: list[SearchResult], today: date) -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content=ANSWER_SYSTEM),
        ChatMessage(role="user", content=answer_user_prompt(question, chunks, today)),
    ]


def citation_retry_message(reason: str, allowed_ids: list[str]) -> ChatMessage:
    return ChatMessage(
        role="user",
        content=CITATION_RETRY.format(reason=reason, allowed_ids=", ".join(allowed_ids)),
    )
