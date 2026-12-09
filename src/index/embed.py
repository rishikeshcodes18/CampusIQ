import logging
import math

import ollama

from src.config import Settings
from src.errors import LlmError
from src.llm.client import OLLAMA_FAILURES, pull_command, with_default_tag

logger = logging.getLogger(__name__)


def normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(value * value for value in vector))
    if length == 0.0:
        return vector
    return [value / length for value in vector]


def format_query(instruction: str, query: str) -> str:
    return f"Instruct: {instruction}\nQuery:{query}"


class Embedder:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.models.embedding
        self.batch_size = settings.embed.batch_size
        self.query_instruction = settings.embed.query_instruction
        self.url = settings.ollama.url
        self.client = ollama.Client(host=self.url, timeout=settings.ollama.timeout_s)
        logger.info("Using Ollama embedding model %s", self.model_name)
        self.check_model_is_pulled()

    def check_model_is_pulled(self) -> None:
        try:
            pulled = {
                with_default_tag(entry.model) for entry in self.client.list().models if entry.model
            }
        except OLLAMA_FAILURES as error:
            raise LlmError(f"Cannot reach Ollama at {self.url}. Start Ollama and retry.") from error
        if with_default_tag(self.model_name) not in pulled:
            raise LlmError(
                f"Embedding model {self.model_name} is not pulled. "
                f"Run: {pull_command(self.model_name)}"
            )

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self.client.embed(model=self.model_name, input=texts)
        except OLLAMA_FAILURES as error:
            raise LlmError(f"Ollama embedding with {self.model_name} failed: {error}") from error
        return [normalize(list(vector)) for vector in response.embeddings]

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self.embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_batch([format_query(self.query_instruction, query)])[0]
