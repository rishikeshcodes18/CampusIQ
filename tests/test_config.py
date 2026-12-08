from pathlib import Path

import pytest
import yaml

from src.config import Settings, load_settings
from src.errors import ConfigError

REAL_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def write_modified_config(tmp_path: Path, section: str, key: str, value: object) -> Path:
    raw_config = yaml.safe_load(REAL_CONFIG_PATH.read_text(encoding="utf-8"))
    raw_config[section][key] = value
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw_config), encoding="utf-8")
    return config_path


def test_real_config_loads() -> None:
    settings = load_settings(REAL_CONFIG_PATH)
    assert isinstance(settings, Settings)
    assert settings.chunk.max_tokens > 0
    assert isinstance(settings.paths.chroma, Path)


def test_wrong_type_gives_clear_error(tmp_path: Path) -> None:
    config_path = write_modified_config(tmp_path, "chunk", "max_tokens", "lots")
    with pytest.raises(ConfigError) as caught:
        load_settings(config_path)
    message = str(caught.value)
    assert "chunk.max_tokens" in message
    assert "lots" in message


@pytest.mark.parametrize("wrong_value", [True, "400", 400.5])
def test_convertible_wrong_type_is_rejected(tmp_path: Path, wrong_value: object) -> None:
    config_path = write_modified_config(tmp_path, "chunk", "max_tokens", wrong_value)
    with pytest.raises(ConfigError, match="chunk.max_tokens"):
        load_settings(config_path)


def test_bool_ratio_is_rejected(tmp_path: Path) -> None:
    config_path = write_modified_config(tmp_path, "extract", "junk_char_ratio", True)
    with pytest.raises(ConfigError, match="extract.junk_char_ratio"):
        load_settings(config_path)


@pytest.mark.parametrize(
    ("key", "value", "expected_message"),
    [
        ("overlap_tokens", 400, "overlap_tokens must be less than max_tokens"),
        ("min_tokens", 400, "min_tokens must be less than max_tokens"),
    ],
)
def test_chunk_sizes_must_fit_max_tokens(
    tmp_path: Path, key: str, value: int, expected_message: str
) -> None:
    config_path = write_modified_config(tmp_path, "chunk", key, value)
    with pytest.raises(ConfigError, match=expected_message):
        load_settings(config_path)


def test_invalid_yaml_gives_clear_error(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_settings(config_path)


def test_empty_file_gives_clear_error(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping at the top level"):
        load_settings(config_path)


def test_out_of_range_ratio_is_rejected(tmp_path: Path) -> None:
    config_path = write_modified_config(tmp_path, "extract", "junk_char_ratio", 1.5)
    with pytest.raises(ConfigError, match="extract.junk_char_ratio"):
        load_settings(config_path)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    config_path = write_modified_config(tmp_path, "retrieve", "top_kk", 5)
    with pytest.raises(ConfigError, match="retrieve.top_kk"):
        load_settings(config_path)


def test_missing_key_is_rejected(tmp_path: Path) -> None:
    raw_config = yaml.safe_load(REAL_CONFIG_PATH.read_text(encoding="utf-8"))
    del raw_config["models"]["embedding"]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw_config), encoding="utf-8")
    with pytest.raises(ConfigError, match="models.embedding"):
        load_settings(config_path)


def test_missing_file_gives_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml")
