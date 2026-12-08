from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.config import Settings, load_settings
from src.index import embed
from src.index.embed import Embedder

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def settings() -> Settings:
    return load_settings(PROJECT_ROOT / "config.yaml")


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    model = MagicMock()
    model.encode.side_effect = lambda texts, **kwargs: np.ones((len(texts), 4))
    model_class = MagicMock(return_value=model)
    monkeypatch.setattr(embed, "SentenceTransformer", model_class)
    return model_class


def test_loads_model_from_config_once(settings: Settings, fake_model: MagicMock) -> None:
    embedder = Embedder(settings)
    embedder.embed(["a"])
    embedder.embed(["b"])
    fake_model.assert_called_once()
    assert fake_model.call_args.args == (settings.models.embedding,)
    assert embedder.model_name == settings.models.embedding


def test_embeds_in_batches_with_normalized_vectors(
    settings: Settings, fake_model: MagicMock
) -> None:
    vectors = Embedder(settings).embed(["one", "two", "three"])
    assert vectors == [[1.0] * 4] * 3
    call_kwargs = fake_model.return_value.encode.call_args.kwargs
    assert call_kwargs["batch_size"] == settings.embed.batch_size
    assert call_kwargs["normalize_embeddings"] is True


def test_empty_input_skips_model(settings: Settings, fake_model: MagicMock) -> None:
    assert Embedder(settings).embed([]) == []
    fake_model.return_value.encode.assert_not_called()
