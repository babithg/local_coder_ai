"""Application settings, loaded from environment variables (or a .env file).

Environment variables (all optional, defaults target a local LiteRT-LM server):

    LLM_BASE_URL      default http://127.0.0.1:9379/v1
    LLM_MODEL         default openai/gemma4-12b
    LLM_API_KEY       default local
    LLM_TEMPERATURE   default 0.0
    LLM_MAX_TOKENS    default 2048
    LLM_TIMEOUT       default 180 (seconds, per LLM call)
    MAX_ITERATIONS    default 3
    PASS_GRADE        default 80
    STREAM_VERBOSE    default 0  (set to 1 to print streamed tokens live)
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = Field(default="http://127.0.0.1:9379/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="openai/gemma4-12b", alias="LLM_MODEL")
    llm_api_key: str = Field(default="local", alias="LLM_API_KEY")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=2048, alias="LLM_MAX_TOKENS")
    llm_timeout: int = Field(default=180, alias="LLM_TIMEOUT")

    max_iterations: int = Field(default=3, alias="MAX_ITERATIONS")
    pass_grade: int = Field(default=80, alias="PASS_GRADE")
    stream_verbose: bool = Field(default=False, alias="STREAM_VERBOSE")

    web_host: str = Field(default="127.0.0.1", alias="WEB_HOST")
    web_port: int = Field(default=5000, alias="WEB_PORT")


@lru_cache
def get_settings() -> Settings:
    return Settings()
