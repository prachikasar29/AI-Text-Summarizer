"""OpenAI provider implementation using the Responses API with streaming."""

from __future__ import annotations

import time
from typing import Any, Callable, Iterator

import openai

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


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Safely read an attribute or dictionary key from SDK response objects."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def build_openai_request_kwargs(request: GenerationRequest) -> dict[str, Any]:
    """Construct the OpenAI Responses API payload honoring model temperature rules."""
    payload: dict[str, Any] = {
        "model": request.model.model_id,
        "instructions": request.system_instruction,
        "input": request.user_prompt,
        "max_output_tokens": request.max_output_tokens,
        "stream": True,
    }
    payload.update(request.model.copy_extra_params())

    temp = request.effective_temperature()
    if temp is not None:
        payload["temperature"] = temp

    return payload


def _extract_usage(response_obj: Any) -> TokenUsage:
    usage = _get_field(response_obj, "usage")
    if usage is None:
        return TokenUsage()
    details = _get_field(usage, "output_tokens_details")
    reasoning_tokens = _get_field(details, "reasoning_tokens")
    return TokenUsage(
        input_tokens=_get_field(usage, "input_tokens"),
        output_tokens=_get_field(usage, "output_tokens"),
        total_tokens=_get_field(usage, "total_tokens"),
        reasoning_tokens=reasoning_tokens,
    )


def map_openai_exception(exc: Exception) -> ProviderError:
    """Translate OpenAI SDK exceptions into safe, user-facing ProviderErrors."""
    if isinstance(exc, ProviderError):
        return exc

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return InvalidAPIKeyError(
            "OpenAI rejected your API key. Check OPENAI_API_KEY in your .env file."
        )
    if isinstance(exc, openai.RateLimitError):
        return RateLimitError(
            "OpenAI rate limit or quota exceeded. Please wait briefly and try again."
        )
    if isinstance(exc, openai.APITimeoutError) or isinstance(exc, TimeoutError):
        return ProviderTimeoutError(
            "The OpenAI request timed out before finishing. Try again or shorten your input."
        )
    if isinstance(exc, openai.NotFoundError):
        return UnknownModelError(
            "The selected OpenAI model was not found or is unavailable for your API key."
        )
    if isinstance(exc, openai.InternalServerError):
        return TransientAPIError(
            "OpenAI is experiencing a temporary server error. Please try again shortly."
        )
    if isinstance(exc, openai.APIConnectionError):
        return TransientAPIError(
            "Could not connect to OpenAI. Check your internet connection and try again."
        )
    if isinstance(exc, openai.BadRequestError):
        msg = str(exc).lower()
        if "model" in msg and ("not found" in msg or "does not exist" in msg):
            return UnknownModelError(
                "The selected OpenAI model does not exist or is not enabled for your account."
            )
        if "safety" in msg or "content" in msg and ("policy" in msg or "filter" in msg):
            return BlockedResponseError(
                "OpenAI blocked this request under its content policy. Try rephrasing."
            )
        return BadRequestError(
            "OpenAI rejected the request parameters. Verify your input and model settings."
        )
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        if status == 429:
            return RateLimitError(
                "OpenAI rate limit or quota exceeded. Please wait briefly and try again."
            )
        if status in (401, 403):
            return InvalidAPIKeyError(
                "OpenAI rejected your API key. Check OPENAI_API_KEY in your .env file."
            )
        if status == 404:
            return UnknownModelError(
                "The selected OpenAI model was not found or is unavailable for your API key."
            )
        if isinstance(status, int) and status >= 500:
            return TransientAPIError(
                "OpenAI is experiencing a temporary server error. Please try again shortly."
            )
        return BadRequestError(
            "OpenAI returned an unexpected API error for this request."
        )
    if isinstance(exc, openai.OpenAIError):
        return TransientAPIError(
            "An unexpected OpenAI error occurred while generating your response."
        )
    return ProviderError("An unexpected error occurred while contacting OpenAI.")


class OpenAIProvider(LLMProvider):
    """Streaming client for the OpenAI Responses API."""

    provider_id = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(api_key)
        self._client_factory = client_factory or openai.OpenAI

    def _stream_once(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        started_at = time.perf_counter()
        payload = build_openai_request_kwargs(request)
        temp_used = request.effective_temperature()

        client = self._client_factory(
            api_key=self._api_key,
            timeout=request.timeout_seconds,
            # Disable SDK-internal retries so our explicit backoff policy runs once.
            max_retries=0,
        )

        collected_chunks: list[str] = []
        final_response: Any = None
        saw_refusal = False

        try:
            stream = client.responses.create(**payload)
            for event in stream:
                event_type = _get_field(event, "type", "")

                if event_type == "response.output_text.delta":
                    delta = _get_field(event, "delta", "")
                    if delta:
                        collected_chunks.append(delta)
                        yield StreamEvent(type="delta", text=delta)
                elif event_type == "response.refusal.delta":
                    saw_refusal = True
                elif event_type in ("response.completed", "response.incomplete"):
                    final_response = _get_field(event, "response")
                elif event_type == "response.failed":
                    failed_response = _get_field(event, "response")
                    error_obj = _get_field(failed_response, "error")
                    code = str(_get_field(error_obj, "code", "")).lower()
                    if "rate_limit" in code:
                        raise RateLimitError(
                            "OpenAI rate limit or quota exceeded. Please try again."
                        )
                    if "content_filter" in code or "policy" in code:
                        raise BlockedResponseError(
                            "OpenAI blocked this response under its content policy."
                        )
                    if "model" in code and "not_found" in code:
                        raise UnknownModelError(
                            "The selected OpenAI model was not found or is unavailable."
                        )
                    raise TransientAPIError(
                        "OpenAI failed to complete the response. Please try again."
                    )
        except ProviderError:
            raise
        except Exception as exc:
            raise map_openai_exception(exc) from None
        finally:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        full_text = "".join(collected_chunks)
        status = _get_field(final_response, "status")
        incomplete_details = _get_field(final_response, "incomplete_details")
        incomplete_reason = _get_field(incomplete_details, "reason")
        truncated = status == "incomplete" and incomplete_reason == "max_output_tokens"
        finish_reason = incomplete_reason or status

        if not full_text.strip():
            if saw_refusal or incomplete_reason == "content_filter":
                raise BlockedResponseError(
                    "OpenAI declined or blocked this response under its content policy."
                )
            if truncated:
                raise EmptyResponseError(
                    "The model hit the output token limit before producing visible text. "
                    "Try shortening your input or choosing a lower-reasoning model."
                )
            raise EmptyResponseError(
                "OpenAI returned an empty response. Try rephrasing your input."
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
                usage=_extract_usage(final_response),
                truncated=truncated,
                finish_reason=str(finish_reason) if finish_reason else None,
                task_id=request.task_id,
                platform=request.platform,
            ),
        )
