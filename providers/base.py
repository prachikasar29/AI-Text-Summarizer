"""Shared provider interface, data models, error taxonomy, and retry logic."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal

from config import (
    MAX_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BACKOFF_BASE_SECONDS,
    ModelSpec,
)


class ProviderError(Exception):
    """Base error with a safe, user-facing message and retry classification."""

    code: str = "provider_error"
    default_message: str = "The AI provider returned an unexpected error."
    retryable: bool = False

    def __init__(
        self,
        user_message: str | None = None,
        *,
        code: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        self.user_message = user_message or self.default_message
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable
        super().__init__(self.user_message)


class MissingAPIKeyError(ProviderError):
    code = "missing_api_key"
    default_message = "API key is missing. Add it to your .env file or environment variables."
    retryable = False


class InvalidAPIKeyError(ProviderError):
    code = "invalid_api_key"
    default_message = (
        "Authentication failed. Verify that your API key is valid and has permission "
        "to access the selected model."
    )
    retryable = False


class RateLimitError(ProviderError):
    code = "rate_limit"
    default_message = (
        "Rate limit or quota exceeded. Wait a moment and try again, or check your "
        "provider billing quota."
    )
    retryable = True


class ProviderTimeoutError(ProviderError):
    code = "timeout"
    default_message = (
        "The request timed out before the provider finished responding. Try again "
        "or shorten your input."
    )
    retryable = True


class TransientAPIError(ProviderError):
    code = "transient_error"
    default_message = (
        "The provider experienced a temporary network or server error. Please try again."
    )
    retryable = True


class UnknownModelError(ProviderError):
    code = "unknown_model"
    default_message = (
        "The selected model was not found or is not available for your account. "
        "Choose a different model."
    )
    retryable = False


class BlockedResponseError(ProviderError):
    code = "blocked_response"
    default_message = (
        "The response was blocked by the provider's safety or content policy filters. "
        "Try rephrasing your input."
    )
    retryable = False


class EmptyResponseError(ProviderError):
    code = "empty_response"
    default_message = (
        "The provider returned an empty response. Try rephrasing your prompt or "
        "choosing a different model."
    )
    retryable = False


class BadRequestError(ProviderError):
    code = "bad_request"
    default_message = (
        "The provider rejected the request parameters. Check your input length and "
        "selected model settings."
    )
    retryable = False


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token usage reported by a provider."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class GenerationRequest:
    """Provider-agnostic request passed to any LLMProvider implementation."""

    model: ModelSpec
    system_instruction: str
    user_prompt: str
    max_output_tokens: int
    temperature: float | None = None
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS
    task_id: str | None = None
    platform: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def effective_temperature(self) -> float | None:
        """Return temperature only when supported by the model, else None."""
        if not self.model.supports_temperature or self.temperature is None:
            return None
        value = float(self.temperature)
        return max(self.model.min_temperature, min(self.model.max_temperature, value))


@dataclass(frozen=True)
class GenerationResult:
    """Final normalized result returned at the end of a completed stream."""

    text: str
    provider: str
    model_id: str
    temperature_used: float | None
    elapsed_seconds: float
    usage: TokenUsage
    truncated: bool = False
    finish_reason: str | None = None
    task_id: str | None = None
    platform: str | None = None


@dataclass(frozen=True)
class StreamEvent:
    """Incremental event yielded by LLMProvider.stream / stream_with_retry."""

    type: Literal["delta", "completed"]
    text: str = ""
    result: GenerationResult | None = None


class LLMProvider(ABC):
    """Unified interface shared by all LLM provider clients."""

    provider_id: str

    def __init__(self, api_key: str) -> None:
        if not api_key or not api_key.strip():
            raise MissingAPIKeyError()
        # Keep the key private and never include it in logs or repr output.
        self._api_key = api_key.strip()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} provider_id={self.provider_id!r}>"

    @abstractmethod
    def _stream_once(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        """Execute a single streaming call and yield delta and completed events."""

    def stream(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        """Execute a single streaming call without retries."""
        return self._stream_once(request)

    def stream_with_retry(
        self,
        request: GenerationRequest,
        *,
        max_retries: int = MAX_RETRIES,
        backoff_base: float = RETRY_BACKOFF_BASE_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> Iterator[StreamEvent]:
        """Stream from the provider, retrying transient errors before output starts."""
        attempt = 0
        started_at = clock_fn()

        while True:
            emitted_any = False
            try:
                for event in self._stream_once(request):
                    if event.type == "delta" and event.text:
                        emitted_any = True
                    if event.type == "completed" and event.result is not None:
                        elapsed = max(0.0, clock_fn() - started_at)
                        final_result = GenerationResult(
                            text=event.result.text,
                            provider=event.result.provider,
                            model_id=event.result.model_id,
                            temperature_used=event.result.temperature_used,
                            elapsed_seconds=elapsed,
                            usage=event.result.usage,
                            truncated=event.result.truncated,
                            finish_reason=event.result.finish_reason,
                            task_id=request.task_id,
                            platform=request.platform,
                        )
                        yield StreamEvent(type="completed", result=final_result)
                    else:
                        yield event
                return
            except ProviderError as err:
                if err.retryable and not emitted_any and attempt < max_retries:
                    delay = backoff_base * (2**attempt)
                    attempt += 1
                    sleep_fn(delay)
                    continue
                raise
