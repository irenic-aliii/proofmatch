from pydantic_settings import BaseSettings, SettingsConfigDict

# Models with strict JSON-schema output, checked 27 Dec 2026 against
# https://console.groq.com/docs/structured-outputs. Any other model gets plain JSON mode.
STRICT_MODELS = {
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "meta-models/muse-spark-open",
}


class Settings(BaseSettings):
    # env_ignore_empty: a blank value in .env means "not set"
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    groq_api_key: str | None = None
    llm_model: str | None = None
    # A blank provider limit means no local cap; Groq's own replies decide.
    llm_rpm: int | None = None
    llm_rpd: int | None = None
    llm_tpm: int | None = None
    llm_timeout_s: float = 20
    llm_max_output_tokens: int = 3000
    visitor_per_hour: int = 20
    cache_path: str = "cache.sqlite3"
    index_path: str = "index.sqlite3"
    model_dir: str = "models"

    @property
    def reader_configured(self) -> bool:
        return bool(self.groq_api_key and self.llm_model)
