from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from src.config import ModelsConfig, OllamaOptions, Settings, load_settings
from src.errors import LlmError
from src.llm import client as client_module
from src.llm.client import ChatMessage, OllamaClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def settings() -> Settings:
    loaded = load_settings(PROJECT_ROOT / "config.yaml")
    models = loaded.models.model_copy(
        update={"llm": "primary-model:7b", "llm_fallback": "fallback-model:3b"}
    )
    ollama_config = loaded.ollama.model_copy(update={"options": OllamaOptions()})
    return loaded.model_copy(update={"models": models, "ollama": ollama_config})


def settings_without_fallback(settings: Settings) -> Settings:
    models = settings.models.model_copy(update={"llm_fallback": None})
    return settings.model_copy(update={"models": models})


def install_fake_ollama(monkeypatch: pytest.MonkeyPatch, pulled: list[str]) -> MagicMock:
    fake_client = MagicMock()
    fake_client.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model=name) for name in pulled]
    )
    fake_client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="hello"))
    monkeypatch.setattr(client_module.ollama, "Client", MagicMock(return_value=fake_client))
    return fake_client


def test_uses_primary_model_from_config(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_ollama(monkeypatch, [settings.models.llm, settings.models.llm_fallback])
    client = OllamaClient(settings)
    assert client.model_name == settings.models.llm
    client_module.ollama.Client.assert_called_once_with(
        host=settings.ollama.url, timeout=settings.ollama.timeout_s
    )


def test_missing_model_says_ollama_pull(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_ollama(monkeypatch, [])
    with pytest.raises(LlmError, match=f"ollama pull {settings.models.llm}"):
        OllamaClient(settings_without_fallback(settings))


def test_missing_both_models_names_both_pulls(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_ollama(monkeypatch, ["other:1b"])
    with pytest.raises(LlmError) as raised:
        OllamaClient(settings)
    assert f"ollama pull {settings.models.llm}" in str(raised.value)
    assert f"ollama pull {settings.models.llm_fallback}" in str(raised.value)


def test_fallback_used_when_primary_missing(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install_fake_ollama(monkeypatch, [settings.models.llm_fallback])
    client = OllamaClient(settings)
    assert client.model_name == settings.models.llm_fallback
    assert "fallback" in caplog.text


def test_untagged_model_name_matches_latest(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_ollama(monkeypatch, ["llama3:latest"])
    models = settings.models.model_copy(update={"llm": "llama3", "llm_fallback": None})
    client = OllamaClient(settings.model_copy(update={"models": models}))
    assert client.model_name == "llama3"


def test_untagged_fallback_name_matches_latest(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_ollama(monkeypatch, ["llama3:latest"])
    models = settings.models.model_copy(update={"llm_fallback": "llama3"})
    client = OllamaClient(settings.model_copy(update={"models": models}))
    assert client.model_name == "llama3"


@pytest.mark.parametrize(("llm", "llm_fallback"), [("", "fallback-model:3b"), ("primary:7b", "")])
def test_empty_model_name_rejected_by_config(llm: str, llm_fallback: str) -> None:
    with pytest.raises(ValidationError):
        ModelsConfig(
            llm=llm,
            llm_fallback=llm_fallback,
            embedding="e",
            reranker="r",
            ocr_lang="en",
            ocr_det="d",
            ocr_rec="r",
        )


def test_ollama_down_gives_clear_error(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = install_fake_ollama(monkeypatch, [])
    fake_client.list.side_effect = ConnectionError("refused")
    with pytest.raises(LlmError, match="Cannot reach Ollama"):
        OllamaClient(settings)


def test_chat_sends_messages_to_chosen_model(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_client = install_fake_ollama(monkeypatch, [settings.models.llm])
    client = OllamaClient(settings)
    schema = {"type": "object"}
    reply = client.chat([ChatMessage(role="user", content="hi")], response_format=schema)
    assert reply == "hello"
    call = fake_client.chat.call_args.kwargs
    assert call["model"] == settings.models.llm
    assert call["messages"] == [{"role": "user", "content": "hi"}]
    assert call["format"] == schema
    assert call["options"] == {}


def test_only_set_options_are_sent(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = install_fake_ollama(monkeypatch, [settings.models.llm])
    options = OllamaOptions(temperature=0.2, num_ctx=8192)
    ollama_config = settings.ollama.model_copy(update={"options": options})
    client = OllamaClient(settings.model_copy(update={"ollama": ollama_config}))
    client.chat([ChatMessage(role="user", content="hi")])
    assert fake_client.chat.call_args.kwargs["options"] == {"temperature": 0.2, "num_ctx": 8192}


def test_chat_failure_raises_llm_error(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = install_fake_ollama(monkeypatch, [settings.models.llm])
    fake_client.chat.side_effect = client_module.ollama.ResponseError("boom")
    with pytest.raises(LlmError, match="failed"):
        OllamaClient(settings).chat([ChatMessage(role="user", content="hi")])


def test_chat_switches_to_fallback_when_primary_fails(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake_client = install_fake_ollama(
        monkeypatch, [settings.models.llm, settings.models.llm_fallback]
    )
    reply = SimpleNamespace(message=SimpleNamespace(content="hello"))
    out_of_memory = client_module.ollama.ResponseError("model requires more system memory")
    fake_client.chat.side_effect = [out_of_memory, reply, reply]
    client = OllamaClient(settings)
    assert client.chat([ChatMessage(role="user", content="hi")]) == "hello"
    assert client.model_name == settings.models.llm_fallback
    assert "Switching to fallback" in caplog.text
    client.chat([ChatMessage(role="user", content="again")])
    used = [call.kwargs["model"] for call in fake_client.chat.call_args_list]
    assert used == [settings.models.llm, settings.models.llm_fallback, settings.models.llm_fallback]


def test_fallback_failure_raises_llm_error(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_client = install_fake_ollama(
        monkeypatch, [settings.models.llm, settings.models.llm_fallback]
    )
    fake_client.chat.side_effect = client_module.ollama.ResponseError("boom")
    client = OllamaClient(settings)
    with pytest.raises(LlmError, match=f"chat with {settings.models.llm_fallback} failed"):
        client.chat([ChatMessage(role="user", content="hi")])
    assert fake_client.chat.call_count == 2


def test_connection_error_does_not_switch_model(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_client = install_fake_ollama(
        monkeypatch, [settings.models.llm, settings.models.llm_fallback]
    )
    fake_client.chat.side_effect = ConnectionError("refused")
    client = OllamaClient(settings)
    with pytest.raises(LlmError, match="failed"):
        client.chat([ChatMessage(role="user", content="hi")])
    assert client.model_name == settings.models.llm
    assert fake_client.chat.call_count == 1
