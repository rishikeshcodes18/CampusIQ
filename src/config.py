from pathlib import Path
from typing import Annotated

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    model_validator,
)

from src.errors import ConfigError

Ratio = Annotated[float, Field(ge=0.0, le=1.0)]
ConfigPath = Annotated[Path, Field(strict=False)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ModelsConfig(StrictModel):
    llm: str
    llm_fallback: str
    embedding: str
    reranker: str
    ocr_lang: str
    ocr_det: str
    ocr_rec: str


class OllamaConfig(StrictModel):
    url: str
    timeout_s: PositiveInt


class PathsConfig(StrictModel):
    documents: ConfigPath
    chroma: ConfigPath
    sqlite: ConfigPath
    courses: ConfigPath
    output: ConfigPath
    eval_questions: ConfigPath
    eval_results: ConfigPath


class ExtractConfig(StrictModel):
    min_text_chars: PositiveInt
    max_image_ratio: Ratio
    image_page_min_text_chars: PositiveInt
    junk_char_ratio: Ratio
    ocr_dpi: PositiveInt
    ocr_max_pixels: PositiveInt


class EmbedConfig(StrictModel):
    batch_size: PositiveInt


class ChunkConfig(StrictModel):
    max_tokens: PositiveInt
    min_tokens: PositiveInt
    overlap_tokens: Annotated[int, Field(ge=0)]
    max_heading_words: PositiveInt

    @model_validator(mode="after")
    def check_sizes_fit_max_tokens(self) -> "ChunkConfig":
        if self.min_tokens >= self.max_tokens:
            raise ValueError("min_tokens must be less than max_tokens")
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be less than max_tokens")
        return self


class RetrieveConfig(StrictModel):
    top_k_each: PositiveInt
    rrf_k: PositiveInt
    rerank_keep: PositiveInt
    rerank_threshold: float


class ConfidenceConfig(StrictModel):
    ocr_warn_below: Ratio
    digit_conf_min: Ratio
    classifier_min: Ratio
    alias_fuzzy_min: Annotated[float, Field(ge=0, le=100)]


class ChatConfig(StrictModel):
    history_turns: Annotated[int, Field(ge=0)]


class AuthConfig(StrictModel):
    jwt_expiry_min: PositiveInt


class Settings(StrictModel):
    models: ModelsConfig
    ollama: OllamaConfig
    paths: PathsConfig
    extract: ExtractConfig
    embed: EmbedConfig
    chunk: ChunkConfig
    retrieve: RetrieveConfig
    confidence: ConfidenceConfig
    chat: ChatConfig
    auth: AuthConfig


def describe_validation_error(error: ValidationError) -> str:
    lines = []
    for issue in error.errors():
        field_path = ".".join(str(part) for part in issue["loc"])
        lines.append(f"  {field_path}: {issue['msg']} (got {issue.get('input')!r})")
    return "\n".join(lines)


def load_settings(config_path: Path) -> Settings:
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    try:
        raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"Config file {config_path} is not valid YAML: {error}") from error
    if not isinstance(raw_config, dict):
        raise ConfigError(f"Config file {config_path} must contain a mapping at the top level")
    try:
        return Settings.model_validate(raw_config)
    except ValidationError as error:
        details = describe_validation_error(error)
        raise ConfigError(f"Invalid config in {config_path}:\n{details}") from error
