import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import ollama
import pytest
from pydantic import BaseModel

from src.api.stream import QueueSink, ndjson_events
from src.config import OllamaOptions, Settings, load_settings
from src.errors import LlmError, StreamCancelledError
from src.llm import client as client_module
from src.llm.answer_stream import StreamingAnswerClient, answer_client, partial_answer_text
from src.llm.client import ChatMessage, OllamaClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MESSAGES = [ChatMessage(role="user", content="hi")]


class RecordingSink:
    def __init__(self, cancel_after: int | None = None) -> None:
        self.events: list[tuple[str, str]] = []
        self.cancel_after = cancel_after

    def text(self, delta: str) -> None:
        self.events.append(("text", delta))

    def reset(self) -> None:
        self.events.append(("reset", ""))

    def cancelled(self) -> bool:
        return self.cancel_after is not None and len(self.events) >= self.cancel_after


class PiecesLlm:
    def __init__(self, replies: list[str], piece_size: int = 3) -> None:
        self.replies = replies
        self.piece_size = piece_size
        self.calls = 0

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        return self.replies[0]

    def chat_stream(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> Iterator[str]:
        reply = self.replies[self.calls]
        self.calls += 1
        size = self.piece_size
        yield from (reply[start : start + size] for start in range(0, len(reply), size))


class PlainLlm:
    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        return ""


def shown_text(sink: RecordingSink) -> str:
    return "".join(text for kind, text in sink.events if kind == "text")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"answer": "Pass mark is', "Pass mark is"),
        ('{"answer": "Line\\nnext', "Line\nnext"),
        ('{"answer": "half escape \\', "half escape "),
        ('{"answer": "half unicode \\u00', "half unicode "),
        ('{"answer": "caf\\u00e9 done", "cited', "café done"),
        ('{"answer": "say \\"hi\\" ok', 'say "hi" ok'),
        ('{"cited_chunk_ids": ["a"], "answer": "late', ""),
        ("{", ""),
        ('{"answer": "hi \\ud83d', "hi "),
        ('{"answer": "hi \\ud83d\\ude', "hi "),
        ('{"answer": "hi \\ud83d\\ude00 there', "hi \U0001f600 there"),
    ],
)
def test_partial_answer_text(raw: str, expected: str) -> None:
    assert partial_answer_text(raw) == expected


def test_streaming_client_sends_answer_pieces_and_returns_full_reply() -> None:
    reply = json.dumps({"answer": 'Total is 50 / 100 "pass"', "cited_chunk_ids": ["c1"]})
    sink = RecordingSink()
    streamed = StreamingAnswerClient(PiecesLlm([reply]), sink)
    assert streamed.chat(MESSAGES, {"type": "object"}) == reply
    assert len(sink.events) > 1
    assert shown_text(sink) == 'Total is 50 / 100 "pass"'
    assert all(kind == "text" for kind, _ in sink.events)


def test_streaming_client_resets_before_retry() -> None:
    first = json.dumps({"answer": "wrong", "cited_chunk_ids": ["bad"]})
    second = json.dumps({"answer": "right", "cited_chunk_ids": ["c1"]})
    sink = RecordingSink()
    streamed = StreamingAnswerClient(PiecesLlm([first, second]), sink)
    streamed.chat(MESSAGES)
    streamed.chat(MESSAGES)
    reset_at = sink.events.index(("reset", ""))
    assert "".join(text for _, text in sink.events[:reset_at]) == "wrong"
    assert "".join(text for _, text in sink.events[reset_at + 1 :]) == "right"


def test_streaming_client_never_splits_an_emoji() -> None:
    reply = json.dumps({"answer": "ok \U0001f600 done", "cited_chunk_ids": ["c1"]})
    sink = RecordingSink()
    StreamingAnswerClient(PiecesLlm([reply], piece_size=1), sink).chat(MESSAGES)
    assert shown_text(sink) == "ok \U0001f600 done"
    assert all(text.encode("utf-8") for kind, text in sink.events if kind == "text")


def test_streaming_client_stops_and_closes_llm_when_reader_leaves() -> None:
    closed: list[bool] = []

    class EndlessLlm:
        def chat_stream(
            self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
        ) -> Iterator[str]:
            try:
                yield '{"answer": "'
                while True:
                    yield "word "
            finally:
                closed.append(True)

    sink = RecordingSink(cancel_after=2)
    with pytest.raises(StreamCancelledError):
        StreamingAnswerClient(EndlessLlm(), sink).chat(MESSAGES)
    assert closed == [True]


class Finished(BaseModel):
    ok: bool = True


def test_ndjson_events_tells_the_worker_when_the_reader_leaves() -> None:
    sinks: list[QueueSink] = []

    def work(sink: QueueSink) -> BaseModel:
        sinks.append(sink)
        sink.text("first")
        sink.reader_left.wait(5)
        return Finished()

    events = ndjson_events(work)
    assert json.loads(next(events)) == {"type": "delta", "text": "first"}
    events.close()
    assert sinks[0].cancelled()


def test_answer_client_streams_only_when_safe() -> None:
    sink = RecordingSink()
    streaming_llm = PiecesLlm([""])
    plain_llm = PlainLlm()
    assert isinstance(answer_client(streaming_llm, sink, False), StreamingAnswerClient)
    assert answer_client(streaming_llm, sink, True) is streaming_llm
    assert answer_client(streaming_llm, None, False) is streaming_llm
    assert answer_client(plain_llm, sink, False) is plain_llm


@pytest.fixture
def settings() -> Settings:
    loaded = load_settings(PROJECT_ROOT / "config.yaml")
    models = loaded.models.model_copy(update={"llm": "primary:7b", "llm_fallback": "spare:3b"})
    ollama_config = loaded.ollama.model_copy(update={"options": OllamaOptions()})
    return loaded.model_copy(update={"models": models, "ollama": ollama_config})


def stream_parts(*contents: str) -> list[SimpleNamespace]:
    return [SimpleNamespace(message=SimpleNamespace(content=text)) for text in contents]


def fake_ollama(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake = MagicMock()
    fake.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model=name) for name in ["primary:7b", "spare:3b"]]
    )
    monkeypatch.setattr(client_module.ollama, "Client", MagicMock(return_value=fake))
    return fake


def test_ollama_chat_stream_yields_pieces(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = fake_ollama(monkeypatch)
    fake.chat.return_value = iter(stream_parts("Hel", "lo", ""))
    client = OllamaClient(settings)
    assert list(client.chat_stream(MESSAGES, {"type": "object"})) == ["Hel", "lo", ""]
    assert fake.chat.call_args.kwargs["stream"] is True
    assert fake.chat.call_args.kwargs["model"] == "primary:7b"


def test_ollama_chat_stream_switches_to_spare_before_any_text(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = fake_ollama(monkeypatch)
    fake.chat.side_effect = [ollama.ResponseError("model broke"), iter(stream_parts("ok"))]
    client = OllamaClient(settings)
    assert list(client.chat_stream(MESSAGES)) == ["ok"]
    assert client.model_name == "spare:3b"


def test_ollama_chat_stream_failure_after_text_raises(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_stream() -> Iterator[SimpleNamespace]:
        yield from stream_parts("partial")
        raise ollama.ResponseError("dropped")

    fake = fake_ollama(monkeypatch)
    fake.chat.return_value = broken_stream()
    client = OllamaClient(settings)
    with pytest.raises(LlmError):
        list(client.chat_stream(MESSAGES))
    assert client.model_name == "primary:7b"
