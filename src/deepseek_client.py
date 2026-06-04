from __future__ import annotations

import json

from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from .config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, MAX_RETRIES, REQUEST_SLEEP_SECONDS


class DeepSeekClientError(RuntimeError):
    """Raised when a DeepSeek API call fails or returns invalid JSON."""


def _build_client() -> OpenAI:
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "replace_me":
        raise DeepSeekClientError(
            "DEEPSEEK_API_KEY is not configured. Set it in .env or the environment before calling DeepSeek."
        )

    return OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")


@retry(
    reraise=True,
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_fixed(REQUEST_SLEEP_SECONDS),
    retry=retry_if_exception_type(DeepSeekClientError),
)
def call_deepseek_json(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
) -> dict:
    """Call DeepSeek in JSON-output mode and return raw text plus parsed JSON."""
    resolved_model = (model or DEEPSEEK_MODEL).strip() or DEEPSEEK_MODEL

    try:
        client = _build_client()
        response = client.chat.completions.create(
            model=resolved_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
    except Exception as exc:  # pragma: no cover - network behavior depends on runtime environment
        raise DeepSeekClientError(f"DeepSeek request failed: {exc}") from exc

    try:
        raw_text = response.choices[0].message.content or ""
    except Exception as exc:
        raise DeepSeekClientError(f"DeepSeek response missing message content: {exc}") from exc

    if not raw_text.strip():
        raise DeepSeekClientError("DeepSeek returned empty response content.")

    try:
        parsed_json = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DeepSeekClientError(f"DeepSeek returned invalid JSON: {exc}") from exc

    return {
        "model": resolved_model,
        "raw_text": raw_text,
        "parsed_json": parsed_json,
    }
