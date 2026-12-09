from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.config import Settings, load_settings
from src.errors import LlmError
from src.index import embed
from src.index.embed import Embedder

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


def make_client(settings: Settings, pulled: list[str]) -> MagicMock:
    client = MagicMock()
    client.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model=name) for name in pulled]
    )
    client.embed.side_effect = lambda model, input: SimpleNamespace(
        embeddings=[[3.0, 4.0] for _ in input]
    )
    return client


@pytest.fixture
def fake_client(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = make_client(settings, [settings.models.embedding])
    monkeypatch.setattr(embed.ollama, "Client", MagicMock(return_value=client))
    return client


def test_uses_embedding_model_from_config(settings: Settings, fake_client: MagicMock) -> None:
    embedder = Embedder(settings)
    embedder.embed(["a"])
    assert embedder.model_name == settings.models.embedding
    assert fake_client.embed.call_args.kwargs["model"] == settings.models.embedding


def test_embeds_in_batches_with_normalized_vectors(
    settings: Settings, fake_client: MagicMock
) -> None:
    texts = [str(number) for number in range(settings.embed.batch_size + 1)]
    vectors = Embedder(settings).embed(texts)
    assert len(vectors) == len(texts)
    assert vectors[0] == [0.6, 0.8]
    assert fake_client.embed.call_count == 2
    assert len(fake_client.embed.call_args_list[0].kwargs["input"]) == settings.embed.batch_size


def test_query_gets_instruction_and_documents_do_not(
    settings: Settings, fake_client: MagicMock
) -> None:
    embedder = Embedder(settings)
    embedder.embed(["document text"])
    assert fake_client.embed.call_args.kwargs["input"] == ["document text"]
    embedder.embed_query("what is the pass mark")
    sent = fake_client.embed.call_args.kwargs["input"][0]
    assert sent == f"Instruct: {settings.embed.query_instruction}\nQuery:what is the pass mark"


def test_empty_input_skips_ollama(settings: Settings, fake_client: MagicMock) -> None:
    assert Embedder(settings).embed([]) == []
    fake_client.embed.assert_not_called()


def test_model_not_pulled_raises_with_pull_command(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_client(settings, ["other:latest"])
    monkeypatch.setattr(embed.ollama, "Client", MagicMock(return_value=client))
    with pytest.raises(LlmError, match="ollama pull"):
        Embedder(settings)
