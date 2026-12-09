from pathlib import Path
from typing import Annotated, Literal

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
    llm: str = Field(min_length=1)
    llm_fallback: str | None = Field(default=None, min_length=1)
    embedding: str
    embedding_tokenizer: str = Field(min_length=1)
    reranker: str
    ocr_lang: str
    ocr_det: str
    ocr_rec: str


class OllamaOptions(StrictModel):
    temperature: Annotated[float, Field(ge=0.0)] | None = None
    top_k: PositiveInt | None = None
    top_p: Ratio | None = None
    min_p: Ratio | None = None
    repeat_penalty: Annotated[float, Field(gt=0.0)] | None = None
    repeat_last_n: Annotated[int, Field(ge=-1)] | None = None
    num_predict: Annotated[int, Field(ge=-1)] | None = None
    num_ctx: PositiveInt | None = None
    seed: int | None = None


class OllamaConfig(StrictModel):
    url: str
    timeout_s: PositiveInt
    options: OllamaOptions


class OcrConfig(StrictModel):
    det_limit_side_len: PositiveInt
    det_limit_type: Literal["min", "max"]
    det_thresh: Ratio
    det_box_thresh: Ratio
    det_unclip_ratio: Annotated[float, Field(gt=0.0)]
    rec_score_thresh: Ratio


class PathsConfig(StrictModel):
    documents: ConfigPath
    chroma: ConfigPath
    sqlite: ConfigPath
    courses: ConfigPath
    output: ConfigPath
    eval_questions: ConfigPath
    eval_router_questions: ConfigPath
    eval_guard_questions: ConfigPath
    eval_data_questions: ConfigPath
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
    query_instruction: str = Field(min_length=1)


class ChunkConfig(StrictModel):
    max_tokens: PositiveInt
    min_tokens: PositiveInt
    overlap_tokens: Annotated[int, Field(ge=0)]
    max_heading_words: PositiveInt
    short_title_words: PositiveInt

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
    bm25_k1: Annotated[float, Field(ge=0.0)]
    bm25_b: Ratio
    bm25_epsilon: Annotated[float, Field(ge=0.0)]
    rule_keep_per_query: PositiveInt
    rule_queries: list[Annotated[str, Field(min_length=1)]]
    rule_syllabus_query: Annotated[str, Field(min_length=1)]


class ConfidenceConfig(StrictModel):
    ocr_warn_below: Ratio
    classifier_min: Ratio
    alias_fuzzy_min: Annotated[float, Field(ge=0, le=100)]


class ChatConfig(StrictModel):
    history_turns: Annotated[int, Field(ge=0)]
    follow_up_max_words: Annotated[int, Field(ge=0)]
    step_tolerance: Annotated[float, Field(ge=0.0)]


class RulesConfig(StrictModel):
    doc_types: list[Annotated[str, Field(min_length=1)]]
    rule_types: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)
    prompt: str = Field(min_length=1)


class QuestionWordsConfig(StrictModel):
    personal: list[Annotated[str, Field(min_length=1)]]
    marks: list[Annotated[str, Field(min_length=1)]]
    grade: list[Annotated[str, Field(min_length=1)]]
    all_courses: list[Annotated[str, Field(min_length=1)]]
    relational: list[Annotated[str, Field(min_length=1)]]
    relational_pronouns: list[Annotated[str, Field(min_length=1)]]
    percent: list[Annotated[str, Field(min_length=1)]]
    compare_above: list[Annotated[str, Field(min_length=1)]]
    compare_below: list[Annotated[str, Field(min_length=1)]]
    compare_at_least: list[Annotated[str, Field(min_length=1)]]
    compare_at_most: list[Annotated[str, Field(min_length=1)]]
    highest: list[Annotated[str, Field(min_length=1)]]
    lowest: list[Annotated[str, Field(min_length=1)]]
    difference: list[Annotated[str, Field(min_length=1)]]
    fuzzy_min_length: PositiveInt
    word_fuzzy_min: Annotated[float, Field(ge=0, le=100)]
    course_aliases: dict[str, str]


class AuthConfig(StrictModel):
    jwt_expiry_min: PositiveInt
    jwt_algorithm: Literal["HS256", "HS384", "HS512"]
    jwt_secret_env: str = Field(min_length=1)
    jwt_secret_min_bytes: PositiveInt


class EvalConfig(StrictModel):
    recall_k: PositiveInt


class Settings(StrictModel):
    models: ModelsConfig
    ollama: OllamaConfig
    paths: PathsConfig
    extract: ExtractConfig
    ocr: OcrConfig
    embed: EmbedConfig
    chunk: ChunkConfig
    retrieve: RetrieveConfig
    confidence: ConfidenceConfig
    chat: ChatConfig
    rules: RulesConfig
    question_words: QuestionWordsConfig
    auth: AuthConfig
    eval: EvalConfig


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
