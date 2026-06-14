import os
import logging
import json
from datetime import datetime, timezone
from pathlib import Path
from openai import OpenAI, AuthenticationError, RateLimitError, APIError

logger = logging.getLogger(__name__)

# ── In-memory cache: {question -> answer} ──────────────────────────────────────
_cache: dict[str, str] = {}

# ── Log file path ──────────────────────────────────────────────────────────────
LOG_PATH = Path("logs/llm_calls.jsonl")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Groq client (OpenAI-compatible) ───────────────────────────────────────────
def _get_client() -> OpenAI:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in the environment.")
    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )


def _log_call(prompt: str, model: str, cached: bool) -> None:
    """Append a JSON line to the LLM call log file."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "prompt_preview": prompt[:200],
        "cached": cached,
    }
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as exc:
        logger.warning("Failed to write log entry: %s", exc)


def call_llm(
    prompt: str,
    model: str = "llama-3.1-8b-instant",
    use_cache: bool = True,
) -> tuple[str, bool]:
    """
    Call the LLM with the given prompt.

    Returns:
        (answer, was_cached) — the text response and whether it came from cache.

    Raises:
        AuthenticationError, RateLimitError, APIError on Groq/OpenAI errors.
    """
    # ── Cache lookup ───────────────────────────────────────────────────────────
    cache_key = f"{model}::{prompt}"
    if use_cache and cache_key in _cache:
        logger.info("Cache HIT for prompt: %s...", prompt[:60])
        _log_call(prompt, model, cached=True)
        return _cache[cache_key], True

    # ── API call ───────────────────────────────────────────────────────────────
    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.7,
        )
        answer: str = response.choices[0].message.content

    except AuthenticationError as exc:
        logger.error("Authentication failed: %s", exc)
        raise
    except RateLimitError as exc:
        logger.error("Rate limit exceeded: %s", exc)
        raise
    except APIError as exc:
        logger.error("Groq API error: %s", exc)
        raise

    # ── Store in cache & log ───────────────────────────────────────────────────
    if use_cache:
        _cache[cache_key] = answer

    _log_call(prompt, model, cached=False)
    logger.info("LLM answered successfully (model=%s).", model)
    return answer, False
