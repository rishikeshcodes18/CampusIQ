import logging
import re
from collections import defaultdict, deque
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import Settings
from src.llm.client import ChatMessage
from src.llm.prompts import ASK_COURSE

logger = logging.getLogger(__name__)

YES_REPLIES = frozenset(
    {"yes", "y", "yeah", "yep", "yup", "correct", "right", "ok", "okay", "sure"}
)
ASK_COURSE_REPLY = re.compile(
    re.escape(ASK_COURSE)
    .replace(re.escape("{course_name}"), ".+")
    .replace(re.escape("{course_code}"), r"(?P<code>[A-Z0-9]+)")
)

FOLLOW_UP_PATTERN = re.compile(
    r"^\s*(?:and|also|what about|how about|no|i meant)\b"
    r"|\b(?:it|its|that|this|these|those|them|same|above|previous|too|as well|the course)\b",
    re.IGNORECASE,
)
REWRITE_SYSTEM = (
    "You decide whether a student's latest message to a college assistant can be understood "
    "without the earlier turns, and rewrite it only if it cannot. Do not answer it.\n"
    "stands_alone: true when the latest message makes sense on its own, even if it is on a "
    "different topic from the earlier turns. false only when it leans on an earlier turn: it "
    "says 'it', 'that', 'this course' or 'what about', or it is only a course, module or "
    "exam name.\n"
    "question: when stands_alone is false, the latest message rewritten as one full question, "
    "filling in only the course, module, topic or exam it leaves out, in the student's own "
    "voice. When stands_alone is true, the latest message unchanged.\n"
    'Reply with JSON only: {"stands_alone": <true or false>, "question": "<text>"}'
)


class ChatClient(Protocol):
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str: ...


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str
    answer: str


class RewriteReply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    stands_alone: bool
    question: str = Field(min_length=1)


class ChatHistory:
    def __init__(self, settings: Settings) -> None:
        self.max_turns = settings.chat.history_turns
        self.turns_by_user: defaultdict[str, deque[Turn]] = defaultdict(
            lambda: deque(maxlen=self.max_turns)
        )

    def add(self, user_id: str, question: str, answer: str) -> None:
        self.turns_by_user[user_id].append(Turn(question=question, answer=answer))

    def recent(self, user_id: str) -> list[Turn]:
        return list(self.turns_by_user.get(user_id, ()))


def format_turns(turns: list[Turn]) -> str:
    return "\n".join(
        f"Turn {index}\nStudent: {turn.question}\nAssistant: {turn.answer}"
        for index, turn in enumerate(turns, start=1)
    )


def rewrite_messages(question: str, turns: list[Turn]) -> list[ChatMessage]:
    prompt = f"Earlier turns:\n{format_turns(turns)}\n\nLatest message: {question}"
    return [
        ChatMessage(role="system", content=REWRITE_SYSTEM),
        ChatMessage(role="user", content=prompt),
    ]


def confirmed_course(question: str, turns: list[Turn]) -> str | None:
    reply_words = " ".join(re.sub(r"[^\w\s]", " ", question).lower().split())
    if not turns or reply_words not in YES_REPLIES:
        return None
    asked = ASK_COURSE_REPLY.fullmatch(turns[-1].answer)
    return asked["code"] if asked else None


def looks_like_follow_up(question: str, settings: Settings) -> bool:
    is_short = len(question.split()) <= settings.chat.follow_up_max_words
    return is_short or FOLLOW_UP_PATTERN.search(question) is not None


def rewrite_question(
    question: str, turns: list[Turn], client: ChatClient, settings: Settings
) -> str:
    if not turns:
        return question
    if not looks_like_follow_up(question, settings):
        logger.info("Message '%s' has no follow-up words: not rewritten", question)
        return question
    reply = client.chat(
        rewrite_messages(question, turns), response_format=RewriteReply.model_json_schema()
    )
    try:
        parsed = RewriteReply.model_validate_json(reply)
    except ValidationError as error:
        logger.warning(
            "Rewrite reply rejected (%d errors): keeping the original question",
            error.error_count(),
        )
        return question
    if parsed.stands_alone:
        logger.info("Message '%s' stands alone: not rewritten", question)
        return question
    logger.info("Rewrote follow-up '%s' as '%s'", question, parsed.question)
    return parsed.question
