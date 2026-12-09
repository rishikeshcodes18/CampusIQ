import logging
from collections.abc import Generator
from typing import Any, Literal

import httpx
import ollama
from pydantic import BaseModel, ConfigDict

from src.config import Settings
from src.errors import LlmError

logger = logging.getLogger(__name__)

OLLAMA_FAILURES = (ConnectionError, ollama.ResponseError, httpx.HTTPError)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


def with_default_tag(model_name: str) -> str:
    return model_name if ":" in model_name else f"{model_name}:latest"


def pull_command(model_name: str) -> str:
    return f"ollama pull {model_name}"


def choose_model(primary: str, fallback: str | None, pulled: set[str]) -> str:
    if with_default_tag(primary) in pulled:
        return primary
    if fallback is None:
        raise LlmError(f"Model {primary} is not pulled. Run: {pull_command(primary)}")
    if with_default_tag(fallback) in pulled:
        logger.warning("Model %s is not pulled. Using fallback %s", primary, fallback)
        return fallback
    raise LlmError(
        f"Models {primary} and {fallback} are not pulled. "
        f"Run: {pull_command(primary)} or {pull_command(fallback)}"
    )


def spare_model(chosen: str, fallback: str | None, pulled: set[str]) -> str | None:
    if fallback is None or fallback == chosen or with_default_tag(fallback) not in pulled:
        return None
    return fallback


class OllamaClient:
    def __init__(self, settings: Settings) -> None:
        self.url = settings.ollama.url
        self.client = ollama.Client(host=self.url, timeout=settings.ollama.timeout_s)
        self.options = settings.ollama.options.model_dump(exclude_none=True)
        pulled = self.pulled_models()
        primary, fallback = settings.models.llm, settings.models.llm_fallback
        self.model_name = choose_model(primary, fallback, pulled)
        self.spare_model = spare_model(self.model_name, fallback, pulled)
        logger.info("Using Ollama model %s", self.model_name)

    def pulled_models(self) -> set[str]:
        try:
            response = self.client.list()
        except OLLAMA_FAILURES as error:
            raise LlmError(f"Cannot reach Ollama at {self.url}. Start Ollama and retry.") from error
        return {with_default_tag(entry.model) for entry in response.models if entry.model}

    def switch_to_spare(self, error: ollama.ResponseError) -> None:
        if self.spare_model is None:
            raise LlmError(f"Ollama chat with {self.model_name} failed: {error}") from error
        logger.warning(
            "Model %s failed (%s). Switching to fallback %s",
            self.model_name,
            error,
            self.spare_model,
        )
        self.model_name, self.spare_model = self.spare_model, None

    def send_chat(self, messages: list[ChatMessage], response_format: dict[str, Any] | None) -> str:
        response = self.client.chat(
            model=self.model_name,
            messages=[message.model_dump() for message in messages],
            format=response_format,
            options=self.options,
        )
        return response.message.content or ""

    def send_chat_stream(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None
    ) -> Generator[str]:
        parts = self.client.chat(
            model=self.model_name,
            messages=[message.model_dump() for message in messages],
            format=response_format,
            options=self.options,
            stream=True,
        )
        for part in parts:
            yield part.message.content or ""

    def chat_stream(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> Generator[str]:
        started = False
        try:
            for piece in self.send_chat_stream(messages, response_format):
                started = True
                yield piece
            return
        except ollama.ResponseError as error:
            if started:
                raise LlmError(f"Ollama chat with {self.model_name} failed: {error}") from error
            self.switch_to_spare(error)
        except OLLAMA_FAILURES as error:
            raise LlmError(f"Ollama chat with {self.model_name} failed: {error}") from error
        try:
            yield from self.send_chat_stream(messages, response_format)
        except OLLAMA_FAILURES as error:
            raise LlmError(f"Ollama chat with {self.model_name} failed: {error}") from error

    def chat(
        self, messages: list[ChatMessage], response_format: dict[str, Any] | None = None
    ) -> str:
        try:
            return self.send_chat(messages, response_format)
        except ollama.ResponseError as error:
            self.switch_to_spare(error)
        except OLLAMA_FAILURES as error:
            raise LlmError(f"Ollama chat with {self.model_name} failed: {error}") from error
        try:
            return self.send_chat(messages, response_format)
        except OLLAMA_FAILURES as error:
            raise LlmError(f"Ollama chat with {self.model_name} failed: {error}") from error
