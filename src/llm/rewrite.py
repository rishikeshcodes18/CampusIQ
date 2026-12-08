import logging
from collections import defaultdict, deque
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import Settings
from src.llm.client import ChatMessage

logger = logging.getLogger(__name__)

REWRITE_SYSTEM = (
    "You rewrite a student's latest message into one full question for a college assistant. "
    "Do not answer it.\n"
    "Use the earlier turns only to fill in what the latest message leaves out, such as the "
    "course, module or topic it refers to.\n"
    "If the latest message already stands alone, return it unchanged.\n"
    'Reply with JSON only: {"question": "<full question>"}'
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


def rewrite_question(question: str, turns: list[Turn], client: ChatClient) -> str:
    if not turns:
        return question
    reply = client.chat(
        rewrite_messages(question, turns), response_format=RewriteReply.model_json_schema()
    )
    try:
        rewritten = RewriteReply.model_validate_json(reply).question
    except ValidationError as error:
        logger.warning(
            "Rewrite reply rejected (%d errors): keeping the original question",
            error.error_count(),
        )
        return question
    logger.info("Rewrote follow-up '%s' as '%s'", question, rewritten)
    return rewritten
