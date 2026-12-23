"""Google Gemini provider implementation using the modern google-genai SDK."""

from __future__ import annotations

import time
from typing import Any, Callable, Iterator

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from providers.base import (
    BadRequestError,
    BlockedResponseError,
    EmptyResponseError,
    GenerationRequest,
    GenerationResult,
    InvalidAPIKeyError,
    LLMProvider,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    StreamEvent,
    TokenUsage,
    TransientAPIError,
    UnknownModelError,
)

_BLOCK_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
    }
)


def _normalize_reason(raw_reason: Any) -> str | None:
    """Convert SDK enum or string finish/block reasons to uppercase names."""
    if raw_reason is None:
        return None
    name = getattr(raw_reason, "name", None)
    text = str(name if name else raw_reason).strip().upper()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text or None


def build_gemini_config_kwargs(request: GenerationRequest) -> dict[str, Any]:
    """Construct GenerateContentConfig arguments honoring model temperature rules."""
    config_kwargs: dict[str, Any] = {
        "system_instruction": request.system_instruction,
        "max_output_tokens": request.max_output_tokens,
    }
    config_kwargs.update(request.model.copy_extra_params())

    # On Gemini 3.x+ models, supports_temperature is False so temperature is omitted.
    temp = request.effective_temperature()
    if temp is not None:
        config_kwargs["temperature"] = temp

    return config_kwargs


def _extract_usage(usage_metadata: Any) -> TokenUsage:
    if usage_metadata is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=getattr(usage_metadata, "prompt_token_count", None),
        output_tokens=getattr(usage_metadata, "candidates_token_count", None),
        total_tokens=getattr(usage_metadata, "total_token_count", None),
        reasoning_tokens=getattr(usage_metadata, "thoughts_token_count", None),
    )


def map_gemini_exception(exc: Exception) -> ProviderError:
    """Translate google-genai SDK exceptions into safe, user-facing ProviderErrors."""
    if isinstance(exc, ProviderError):
        return exc

    exc_name = type(exc).__name__.lower()
    if isinstance(exc, TimeoutError) or "timeout" in exc_name:
        return ProviderTimeoutError(
            "The Gemini request timed out before finishing. Try again or shorten your input."
        )

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = str(getattr(exc, "message", "") or exc).lower()

        if code in (401, 403) or "api_key_invalid" in msg or "api key not valid" in msg:
            return InvalidAPIKeyError(
                "Google Gemini rejected your API key. Check GEMINI_API_KEY in your .env file."
            )
        if code == 404 or ("model" in msg and "not found" in msg):
            return UnknownModelError(
                "The selected Gemini model was not found or is unavailable for your API key."
            )
        if code == 429 or "resource_exhausted" in msg or "quota" in msg:
            return RateLimitError(
                "Gemini rate limit or quota exceeded. Please wait briefly and try again."
            )
        if code in (408, 504) or "deadline_exceeded" in msg:
            return ProviderTimeoutError(
                "The Gemini request timed out before finishing. Try again or shorten your input."
            )
        if code in (500, 502, 503) or "unavailable" in msg or "internal" in msg:
            return TransientAPIError(
                "Google Gemini is experiencing a temporary server error. Please try again shortly."
            )
        if code == 400:
            if "safety" in msg or "blocked" in msg:
                return BlockedResponseError(
                    "Google Gemini blocked this request under its safety policy. Try rephrasing."
                )
            return BadRequestError(
                "Google Gemini rejected the request parameters. Verify your input and model settings."
            )
        return TransientAPIError(
            "An unexpected Google Gemini API error occurred while generating your response."
        )

    if isinstance(exc, (ConnectionError, OSError)) or "connect" in exc_name:
        return TransientAPIError(
            "Could not connect to Google Gemini. Check your internet connection and try again."
        )

    return ProviderError("An unexpected error occurred while contacting Google Gemini.")


class GeminiProvider(LLMProvider):
    """Streaming client for the Google Gemini Developer API via google-genai."""

    provider_id = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(api_key)
        self._client_factory = client_factory or genai.Client

    def _stream_once(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        started_at = time.perf_counter()
        config_kwargs = build_gemini_config_kwargs(request)
        temp_used = request.effective_temperature()

        # google-genai HttpOptions.timeout expects milliseconds.
        http_options = genai_types.HttpOptions(
            timeout=max(1000, int(request.timeout_seconds * 1000))
        )
        config = genai_types.GenerateContentConfig(**config_kwargs)
        client = self._client_factory(api_key=self._api_key, http_options=http_options)

        collected_chunks: list[str] = []
        last_usage: Any = None
        finish_reason: str | None = None
        block_reason: str | None = None

        try:
            response_stream = client.models.generate_content_stream(
                model=request.model.model_id,
                contents=request.user_prompt,
                config=config,
            )
            for chunk in response_stream:
                prompt_feedback = getattr(chunk, "prompt_feedback", None)
                if prompt_feedback is not None:
                    fb_reason = _normalize_reason(
                        getattr(prompt_feedback, "block_reason", None)
                    )
                    if fb_reason and fb_reason != "BLOCK_REASON_UNSPECIFIED":
                        block_reason = fb_reason
                        raise BlockedResponseError(
                            "Google Gemini blocked this prompt under its safety policy "
                            f"({fb_reason}). Try rephrasing your input."
                        )

                candidates = getattr(chunk, "candidates", None) or []
                for candidate in candidates:
                    cand_reason = _normalize_reason(
                        getattr(candidate, "finish_reason", None)
                    )
                    if cand_reason:
                        finish_reason = cand_reason

                usage_metadata = getattr(chunk, "usage_metadata", None)
                if usage_metadata is not None:
                    last_usage = usage_metadata

                try:
                    chunk_text = getattr(chunk, "text", None)
                except ValueError:
                    chunk_text = None

                if chunk_text:
                    collected_chunks.append(chunk_text)
                    yield StreamEvent(type="delta", text=chunk_text)
        except ProviderError:
            raise
        except Exception as exc:
            raise map_gemini_exception(exc) from None
        finally:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        full_text = "".join(collected_chunks)
        truncated = finish_reason == "MAX_TOKENS"

        if not full_text.strip():
            if block_reason or (finish_reason in _BLOCK_FINISH_REASONS):
                detail = block_reason or finish_reason
                raise BlockedResponseError(
                    "Google Gemini blocked this response under its safety or policy filters "
                    f"({detail}). Try rephrasing your input."
                )
            if truncated:
                raise EmptyResponseError(
                    "Gemini hit the output token limit before producing visible text. "
                    "Try shortening your input."
                )
            raise EmptyResponseError(
                "Google Gemini returned an empty response. Try rephrasing your input."
            )

        elapsed = max(0.0, time.perf_counter() - started_at)
        yield StreamEvent(
            type="completed",
            result=GenerationResult(
                text=full_text,
                provider=self.provider_id,
                model_id=request.model.model_id,
                temperature_used=temp_used,
                elapsed_seconds=elapsed,
                usage=_extract_usage(last_usage),
                truncated=truncated,
                finish_reason=finish_reason,
                task_id=request.task_id,
                platform=request.platform,
            ),
        )
