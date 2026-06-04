from __future__ import annotations

import json

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from .config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, MAX_RETRIES, REQUEST_SLEEP_SECONDS


REQUEST_TIMEOUT_SECONDS = 120.0


class DeepSeekClientError(RuntimeError):
    """Raised when a DeepSeek API call fails or returns invalid JSON."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retriable: bool = False,
        rate_limited: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retriable = retriable
        self.rate_limited = rate_limited


def _require_api_key() -> str:
    api_key = DEEPSEEK_API_KEY.strip()
    if not api_key or api_key == "replace_me":
        raise DeepSeekClientError(
            "DEEPSEEK_API_KEY is not configured. Set it in .env or the environment before calling DeepSeek."
        )
    return api_key


def _build_client() -> OpenAI:
    return OpenAI(
        api_key=_require_api_key(),
        base_url="https://api.deepseek.com",
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


def _build_async_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=_require_api_key(),
        base_url="https://api.deepseek.com",
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


def _parse_response_json(response: object, resolved_model: str) -> dict:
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


def _wrap_openai_exception(exc: Exception) -> DeepSeekClientError:
    if isinstance(exc, APIStatusError):
        status_code = int(getattr(exc, "status_code", 0) or 0)
        retriable = status_code in {408, 409, 429, 500, 502, 503, 504}
        return DeepSeekClientError(
            f"DeepSeek request failed with status {status_code}: {exc}",
            status_code=status_code,
            retriable=retriable,
            rate_limited=status_code == 429,
        )

    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return DeepSeekClientError(
            f"DeepSeek request failed: {exc}",
            retriable=True,
        )

    return DeepSeekClientError(f"DeepSeek request failed: {exc}")


def call_deepseek_json_once(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
) -> dict:
    """Call DeepSeek once in JSON-output mode and return raw text plus parsed JSON."""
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
        raise _wrap_openai_exception(exc) from exc

    return _parse_response_json(response, resolved_model)


async def call_deepseek_json_async(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
) -> dict:
    """Async variant used by parallel full round1 scoring."""
    resolved_model = (model or DEEPSEEK_MODEL).strip() or DEEPSEEK_MODEL

    try:
        client = _build_async_client()
        response = await client.chat.completions.create(
            model=resolved_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
    except Exception as exc:  # pragma: no cover - network behavior depends on runtime environment
        raise _wrap_openai_exception(exc) from exc

    return _parse_response_json(response, resolved_model)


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
    """Backward-compatible sync helper for existing serial/sample flows."""
    return call_deepseek_json_once(system_prompt, user_prompt, model=model)
