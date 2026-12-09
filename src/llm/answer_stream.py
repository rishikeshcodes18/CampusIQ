import json
import logging
import re
from collections.abc import Generator
from contextlib import closing
from typing import Any, Protocol, runtime_checkable

from src.errors import StreamCancelledError
from src.llm.answer import ChatClient
from src.llm.client import ChatMessage

logger = logging.getLogger(__name__)

ANSWER_FIELD_START = re.compile(r'\s*\{\s*"answer"\s*:\s*"')
UNICODE_ESCAPE_LENGTH = 6
SHORT_ESCAPE_LENGTH = 2
HIGH_SURROGATE_ESCAPE = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}")


class AnswerSink(Protocol):
    def text(self, delta: str) -> None: ...

    def reset(self) -> None: ...

    def cancelled(self) -> bool: ...


@runtime_checkable
class StreamingChatClient(Protocol):
    def chat_stream(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> Generator[str]: ...


def escape_length(raw: str, index: int) -> int:
    if raw[index + 1 : index + 2] != "u":
        return SHORT_ESCAPE_LENGTH
    if HIGH_SURROGATE_ESCAPE.match(raw, index):
        return UNICODE_ESCAPE_LENGTH * 2
    return UNICODE_ESCAPE_LENGTH


def complete_string_end(raw: str, start: int) -> int:
    index = start
    while index < len(raw):
        if raw[index] == '"':
            return index
        if raw[index] != "\\":
            index += 1
            continue
        length = escape_length(raw, index)
        if index + length > len(raw):
            return index
        index += length
    return index


def partial_answer_text(raw: str) -> str:
    match = ANSWER_FIELD_START.match(raw)
    if match is None:
        return ""
    end = complete_string_end(raw, match.end())
    try:
        return json.loads(f'"{raw[match.end() : end]}"', strict=False)
    except json.JSONDecodeError:
        return ""


class StreamingAnswerClient:
    def __init__(self, client: StreamingChatClient, sink: AnswerSink) -> None:
        self.client = client
        self.sink = sink
        self.answer_calls = 0

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        if self.answer_calls:
            logger.info("Answer retried: telling the stream to drop the shown text")
            self.sink.reset()
        self.answer_calls += 1
        raw, shown = "", ""
        with closing(self.client.chat_stream(messages, response_format)) as pieces:
            for piece in pieces:
                if self.sink.cancelled():
                    raise StreamCancelledError("The reader left before the answer finished")
                raw += piece
                text = partial_answer_text(raw)
                if len(text) > len(shown) and text.startswith(shown):
                    self.sink.text(text[len(shown) :])
                    shown = text
        return raw


def answer_client(
    client: ChatClient, sink: AnswerSink | None, concept_possible: bool
) -> ChatClient:
    if sink is None or concept_possible or not isinstance(client, StreamingChatClient):
        return client
    return StreamingAnswerClient(client, sink)
