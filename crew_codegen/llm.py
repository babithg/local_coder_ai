"""LLM factory and LiteRT-LM server health check."""

import logging
import os
import sys

import requests
from crewai import LLM

from .config import get_settings

logger = logging.getLogger(__name__)

HEALTH_CHECK_TIMEOUT = 5  # seconds


def check_server() -> str | None:
    """Return an error message if the LiteRT-LM server is unreachable, else None."""
    settings = get_settings()
    url = f"{settings.llm_base_url.rstrip('/')}/models"
    try:
        response = requests.get(url, timeout=HEALTH_CHECK_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as exc:
        return f"cannot reach the LiteRT-LM server at {url} ({exc})"
    model_ids = [m.get("id") for m in response.json().get("data", [])]
    logger.info("LiteRT-LM server OK at %s (models: %s)", url, model_ids)
    return None


def health_check() -> None:
    """Verify the LiteRT-LM server is reachable; exit with a clear error if not."""
    error = check_server()
    if error:
        sys.exit(
            f"ERROR: {error}.\n"
            "Start it first, e.g.:\n"
            "    litert-lm serve --host 127.0.0.1 --port 9379\n"
            "or set LLM_BASE_URL to where your server is listening."
        )


def make_llm() -> LLM:
    """Build the CrewAI LLM pointed at the local OpenAI-compatible server."""
    settings = get_settings()
    # CrewAI's output_pydantic structured-output step (instructor) reads
    # credentials from the environment, not from this LLM object.
    os.environ.setdefault("OPENAI_API_KEY", settings.llm_api_key)
    os.environ.setdefault("OPENAI_API_BASE", settings.llm_base_url)
    os.environ.setdefault("OPENAI_BASE_URL", settings.llm_base_url)
    return LLM(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
        stream=True,
    )
