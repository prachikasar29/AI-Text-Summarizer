"""Tests for provider payload building, temperature rules, retries, and errors."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Iterator

import httpx
import openai
import pytest
from google.genai import errors as genai_errors

from config import get_model_spec
from providers import get_provider
from providers.base import (
    BadRequestError,
    BlockedResponseError,
    EmptyResponseError,
    GenerationRequest,
    GenerationResult,
    InvalidAPIKeyError,
    LLMProvider,
    MissingAPIKeyError,
    ProviderTimeoutError,
    RateLimitError,
    StreamEvent,
    TokenUsage,
    TransientAPIError,
    UnknownModelError,
)
from providers.gemini_client import (
    GeminiProvider,
    build_gemini_config_kwargs,
    map_gemini_exception,
)
from providers.openai_client import (
    OpenAIProvider,
    build_openai_request_kwargs,
    map_openai_exception,
)


def _make_request(model_id: str, temperature: float | None = 0.7) -> GenerationRequest:
    return GenerationRequest(
        model=get_model_spec(model_id),
        system_instruction="System rules.",
        user_prompt="<user_input>Hello</user_input>",
        max_output_tokens=500,
        temperature=temperature,
        timeout_seconds=30.0,
        task_id="blog",
    )


def _httpx_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://example.invalid/v1/responses")
    return httpx.Response(status_code=status_code, request=req)


def test_openai_payload_sends_temperature_and_reasoning_none_for_gpt6_luna() -> None:
    payload = build_openai_request_kwargs(_make_request("gpt-6-luna", temperature=0.8))
    assert payload["model"] == "gpt-6-luna"
    assert payload["temperature"] == 0.8
    assert payload["reasoning"] == {"effort": "none"}
    assert payload["stream"] is True


def test_openai_payload_omits_temperature_for_reasoning_only_models() -> None:
    for model_id in ("gpt-6.2-sol", "gpt-6.3-astra"):
        payload = build_openai_request_kwargs(_make_request(model_id, temperature=0.9))
        assert "temperature" not in payload
        assert payload["reasoning"] == {"effort": "medium"}


def test_gemini_config_omits_temperature_for_gemini_3_models() -> None:
    for model_id in (
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    ):
        cfg = build_gemini_config_kwargs(_make_request(model_id, temperature=0.9))
        assert "temperature" not in cfg
        assert cfg["system_instruction"] == "System rules."
        assert cfg["max_output_tokens"] == 500


def test_openai_streaming_success_and_usage() -> None:
    captured: dict[str, Any] = {}

    class FakeResponses:
        def create(self, **kwargs: Any) -> Iterator[Any]:
            captured.update(kwargs)
            yield SimpleNamespace(type="response.output_text.delta", delta="Hello ")
            yield SimpleNamespace(type="response.output_text.delta", delta="world!")
            yield SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="completed",
                    incomplete_details=None,
                    usage=SimpleNamespace(
                        input_tokens=12,
                        output_tokens=5,
                        total_tokens=17,
                        output_tokens_details=SimpleNamespace(reasoning_tokens=0),
                    ),
                ),
            )

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured["client_kwargs"] = kwargs
            self.responses = FakeResponses()

        def close(self) -> None:
            captured["closed"] = True

    provider = OpenAIProvider(api_key="sk-test-dummy", client_factory=FakeClient)
    events = list(provider.stream(_make_request("gpt-6-luna", temperature=0.4)))

    assert captured["client_kwargs"]["max_retries"] == 0
    assert captured["client_kwargs"]["timeout"] == 30.0
    assert captured["temperature"] == 0.4
    assert captured["reasoning"] == {"effort": "none"}
    assert captured["closed"] is True
    assert "sk-test-dummy" not in repr(provider)

    deltas = [e.text for e in events if e.type == "delta"]
    completed = [e.result for e in events if e.type == "completed"][0]
    assert "".join(deltas) == "Hello world!"
    assert completed is not None
    assert completed.text == "Hello world!"
    assert completed.temperature_used == 0.4
    assert completed.truncated is False
    assert completed.usage.total_tokens == 17


def test_openai_streaming_truncation_detected() -> None:
    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = self

        def create(self, **kwargs: Any) -> Iterator[Any]:
            yield SimpleNamespace(type="response.output_text.delta", delta="Partial text")
            yield SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    usage=None,
                ),
            )

    provider = OpenAIProvider(api_key="sk-test-dummy", client_factory=FakeClient)
    events = list(provider.stream(_make_request("gpt-6-luna", temperature=0.5)))
    completed = [e.result for e in events if e.type == "completed"][0]
    assert completed is not None
    assert completed.truncated is True
    assert completed.finish_reason == "max_output_tokens"


def test_openai_streaming_empty_and_refusal_errors() -> None:
    class EmptyClient:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = self

        def create(self, **kwargs: Any) -> Iterator[Any]:
            yield SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="completed", incomplete_details=None, usage=None),
            )

    with pytest.raises(EmptyResponseError):
        list(
            OpenAIProvider("sk-test", client_factory=EmptyClient).stream(
                _make_request("gpt-6-luna")
            )
        )

    class RefusalClient:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = self

        def create(self, **kwargs: Any) -> Iterator[Any]:
            yield SimpleNamespace(type="response.refusal.delta", delta="Cannot comply.")
            yield SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="completed", incomplete_details=None, usage=None),
            )

    with pytest.raises(BlockedResponseError):
        list(
            OpenAIProvider("sk-test", client_factory=RefusalClient).stream(
                _make_request("gpt-6-luna")
            )
        )


def test_gemini_streaming_success_timeout_ms_and_truncation() -> None:
    captured: dict[str, Any] = {}

    class FakeModels:
        def generate_content_stream(self, **kwargs: Any) -> Iterator[Any]:
            captured.update(kwargs)
            yield SimpleNamespace(
                text="Gemini ",
                prompt_feedback=None,
                candidates=[],
                usage_metadata=None,
            )
            yield SimpleNamespace(
                text="output",
                prompt_feedback=None,
                candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=10,
                    candidates_token_count=20,
                    total_token_count=30,
                    thoughts_token_count=0,
                ),
            )

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured["client_kwargs"] = kwargs
            self.models = FakeModels()

        def close(self) -> None:
            captured["closed"] = True

    provider = GeminiProvider(api_key="gm-test-dummy", client_factory=FakeClient)
    events = list(provider.stream(_make_request("gemini-3.1-flash-lite", temperature=0.8)))

    assert captured["client_kwargs"]["http_options"].timeout == 30_000
    assert captured["config"].temperature is None
    assert captured["closed"] is True
    assert "gm-test-dummy" not in repr(provider)

    completed = [e.result for e in events if e.type == "completed"][0]
    assert completed is not None
    assert completed.text == "Gemini output"
    assert completed.temperature_used is None
    assert completed.truncated is True
    assert completed.usage.total_tokens == 30


def test_gemini_blocked_prompt_and_empty_response() -> None:
    class BlockedClient:
        def __init__(self, **kwargs: Any) -> None:
            self.models = self

        def generate_content_stream(self, **kwargs: Any) -> Iterator[Any]:
            yield SimpleNamespace(
                prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
                candidates=[],
                usage_metadata=None,
                text="",
            )

    with pytest.raises(BlockedResponseError):
        list(
            GeminiProvider("gm-test", client_factory=BlockedClient).stream(
                _make_request("gemini-3.1-flash-lite")
            )
        )

    class ValueErrorChunkClient:
        def __init__(self, **kwargs: Any) -> None:
            self.models = self

        def generate_content_stream(self, **kwargs: Any) -> Iterator[Any]:
            class Chunk:
                prompt_feedback = None
                candidates = [SimpleNamespace(finish_reason="STOP")]
                usage_metadata = None

                @property
                def text(self) -> str:
                    raise ValueError("No text parts")

            yield Chunk()

    with pytest.raises(EmptyResponseError):
        list(
            GeminiProvider("gm-test", client_factory=ValueErrorChunkClient).stream(
                _make_request("gemini-3.1-flash-lite")
            )
        )


def test_openai_exception_mapping() -> None:
    assert isinstance(
        map_openai_exception(
            openai.AuthenticationError("bad key", response=_httpx_response(401), body=None)
        ),
        InvalidAPIKeyError,
    )
    assert isinstance(
        map_openai_exception(
            openai.RateLimitError("slow down", response=_httpx_response(429), body=None)
        ),
        RateLimitError,
    )
    assert isinstance(
        map_openai_exception(
            openai.NotFoundError("no model", response=_httpx_response(404), body=None)
        ),
        UnknownModelError,
    )
    assert isinstance(
        map_openai_exception(
            openai.BadRequestError("invalid arg", response=_httpx_response(400), body=None)
        ),
        BadRequestError,
    )
    req = httpx.Request("POST", "https://example.invalid")
    assert isinstance(
        map_openai_exception(openai.APITimeoutError(request=req)),
        ProviderTimeoutError,
    )
    assert isinstance(
        map_openai_exception(
            openai.InternalServerError("boom", response=_httpx_response(500), body=None)
        ),
        TransientAPIError,
    )


def test_gemini_exception_mapping() -> None:
    assert isinstance(
        map_gemini_exception(genai_errors.APIError(401, {"error": {"message": "bad key"}})),
        InvalidAPIKeyError,
    )
    assert isinstance(
        map_gemini_exception(
            genai_errors.APIError(404, {"error": {"message": "model not found"}})
        ),
        UnknownModelError,
    )
    assert isinstance(
        map_gemini_exception(
            genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})
        ),
        RateLimitError,
    )
    assert isinstance(
        map_gemini_exception(
            genai_errors.APIError(504, {"error": {"message": "DEADLINE_EXCEEDED"}})
        ),
        ProviderTimeoutError,
    )
    assert isinstance(
        map_gemini_exception(
            genai_errors.APIError(503, {"error": {"message": "UNAVAILABLE"}})
        ),
        TransientAPIError,
    )
    assert isinstance(map_gemini_exception(TimeoutError("timed out")), ProviderTimeoutError)


class _ScriptedProvider(LLMProvider):
    provider_id = "scripted"

    def __init__(self, script: list[Any]) -> None:
        super().__init__("dummy-key")
        self._script = script
        self.attempts = 0

    def _stream_once(self, request: GenerationRequest) -> Iterator[StreamEvent]:
        action = self._script[self.attempts]
        self.attempts += 1
        for item in action:
            if isinstance(item, Exception):
                raise item
            yield item


def _completed_event(text: str = "Done") -> StreamEvent:
    return StreamEvent(
        type="completed",
        result=GenerationResult(
            text=text,
            provider="scripted",
            model_id="gpt-6-luna",
            temperature_used=0.5,
            elapsed_seconds=0.1,
            usage=TokenUsage(input_tokens=1, output_tokens=1, total_tokens=2),
        ),
    )


def test_retry_retries_transient_errors_up_to_twice_with_backoff() -> None:
    sleeps: list[float] = []
    provider = _ScriptedProvider(
        [
            [RateLimitError()],
            [ProviderTimeoutError()],
            [StreamEvent(type="delta", text="Recovered"), _completed_event("Recovered")],
        ]
    )
    events = list(
        provider.stream_with_retry(
            _make_request("gpt-6-luna"),
            max_retries=2,
            backoff_base=1.0,
            sleep_fn=sleeps.append,
        )
    )
    assert provider.attempts == 3
    assert sleeps == [1.0, 2.0]
    assert any(e.type == "completed" and e.result.text == "Recovered" for e in events)


def test_retry_stops_after_max_retries() -> None:
    sleeps: list[float] = []
    provider = _ScriptedProvider(
        [[TransientAPIError()], [TransientAPIError()], [TransientAPIError()]]
    )
    with pytest.raises(TransientAPIError):
        list(
            provider.stream_with_retry(
                _make_request("gpt-6-luna"),
                max_retries=2,
                backoff_base=0.5,
                sleep_fn=sleeps.append,
            )
        )
    assert provider.attempts == 3
    assert sleeps == [0.5, 1.0]


def test_retry_never_retries_permanent_errors_or_partial_streams() -> None:
    sleeps: list[float] = []
    permanent = _ScriptedProvider([[InvalidAPIKeyError()]])
    with pytest.raises(InvalidAPIKeyError):
        list(permanent.stream_with_retry(_make_request("gpt-6-luna"), sleep_fn=sleeps.append))
    assert permanent.attempts == 1
    assert sleeps == []

    mid_stream = _ScriptedProvider(
        [[StreamEvent(type="delta", text="Half"), TransientAPIError()]]
    )
    with pytest.raises(TransientAPIError):
        list(mid_stream.stream_with_retry(_make_request("gpt-6-luna"), sleep_fn=sleeps.append))
    assert mid_stream.attempts == 1
    assert sleeps == []


def test_get_provider_raises_missing_key_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        get_provider("openai")
    with pytest.raises(MissingAPIKeyError):
        get_provider("gemini")
