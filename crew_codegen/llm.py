"""LLM factory and LiteRT-LM server health check."""

import logging
import sys

import requests
from crewai import LLM

from .config import get_settings

logger = logging.getLogger(__name__)

HEALTH_CHECK_TIMEOUT = 5  # seconds


def health_check() -> None:
    """Verify the LiteRT-LM server is reachable; exit with a clear error if not."""
    settings = get_settings()
    url = f"{settings.llm_base_url.rstrip('/')}/models"
    try:
        response = requests.get(url, timeout=HEALTH_CHECK_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as exc:
        sys.exit(
            f"ERROR: cannot reach the LiteRT-LM server at {url} ({exc}).\n"
            "Start it first, e.g.:\n"
            "    litert-lm serve --model gemma4-12b --host 127.0.0.1 --port 9379\n"
            "or set LLM_BASE_URL to where your server is listening."
        )
    model_ids = [m.get("id") for m in response.json().get("data", [])]
    logger.info("LiteRT-LM server OK at %s (models: %s)", url, model_ids)


def make_llm() -> LLM:
    """Build the CrewAI LLM pointed at the local OpenAI-compatible server."""
    settings = get_settings()
    return LLM(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
        stream=True,
    )
