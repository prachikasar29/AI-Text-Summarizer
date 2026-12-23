"""Tests for config registry integrity, formatting, exports, and social limits."""

from __future__ import annotations

import pytest

from config import (
    MODEL_REGISTRY,
    PROVIDERS,
    describe_temperature,
    get_models_for_provider,
    is_provider_configured,
)
from formatting import (
    build_download_filename,
    build_export_content,
    format_temperature_display,
    format_usage_summary,
    parse_social_variants,
)
from providers.base import GenerationResult, TokenUsage


def test_registry_defaults_and_required_fields() -> None:
    assert PROVIDERS["openai"].default_model_id == "gpt-6-luna"
    assert PROVIDERS["gemini"].default_model_id == "gemini-3.1-flash-lite"

    luna = MODEL_REGISTRY["gpt-6-luna"]
    assert luna.supports_temperature is True
    assert luna.required_extra_params == {"reasoning": {"effort": "none"}}

    gemini_lite = MODEL_REGISTRY["gemini-3.1-flash-lite"]
    assert gemini_lite.supports_temperature is False
    assert gemini_lite.temperature_note

    for provider_id, spec in PROVIDERS.items():
        models = get_models_for_provider(provider_id)
        assert any(m.model_id == spec.default_model_id for m in models)


def test_only_one_provider_key_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-only-openai")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert is_provider_configured("openai") is True
    assert is_provider_configured("gemini") is False


def test_describe_temperature_ranges() -> None:
    assert "focused" in describe_temperature(0.1).lower()
    assert "balanced" in describe_temperature(0.4).lower()
    assert "varied" in describe_temperature(0.8).lower()
    assert "creative" in describe_temperature(1.2).lower()
    assert "experimental" in describe_temperature(1.9).lower()


def test_social_variant_parser_counts_and_flags_overflow() -> None:
    over = "A" * 295
    ok = "Short post launching today! #dev #cli"
    raw = f"### Variant 1\n{ok}\n\n### Variant 2\n{over}\n"

    checks = parse_social_variants(raw, "X")
    assert len(checks) == 2

    assert checks[0].heading == "Variant 1"
    assert checks[0].char_count == len(ok)
    assert checks[0].limit == 280
    assert checks[0].exceeds_limit is False
    assert checks[0].overflow == 0

    assert checks[1].heading == "Variant 2"
    assert checks[1].char_count == 295
    assert checks[1].exceeds_limit is True
    assert checks[1].overflow == 15


def test_social_variant_parser_fallback_without_headings_and_fence_strip() -> None:
    raw = "```\nHello LinkedIn network!\n```"
    checks = parse_social_variants(raw, "LinkedIn")
    assert len(checks) == 1
    assert checks[0].text == "Hello LinkedIn network!"
    assert checks[0].char_count == len("Hello LinkedIn network!")
    assert checks[0].limit == 3000
    assert checks[0].exceeds_limit is False


def test_social_variant_parser_rejects_unknown_platform() -> None:
    with pytest.raises(ValueError):
        parse_social_variants("hello", "TikTok")


def test_formatting_and_export_helpers() -> None:
    result = GenerationResult(
        text="# Hello\n\nBody text.",
        provider="openai",
        model_id="gpt-6-luna",
        temperature_used=0.8,
        elapsed_seconds=1.23,
        usage=TokenUsage(input_tokens=50, output_tokens=100, total_tokens=150),
        truncated=True,
        task_id="blog",
    )

    assert format_temperature_display(0.8) == "0.8"
    assert format_temperature_display(None) == "Default (not sent)"
    assert format_usage_summary(result.usage) == "In: 50 | Out: 100 | Total: 150"
    assert format_usage_summary(TokenUsage()) == "Unavailable"

    md_export = build_export_content(result, "Blog Post", as_markdown=True)
    assert "truncated at token limit" in md_export
    assert "gpt-6-luna" in md_export
    assert "# Hello" in md_export

    txt_export = build_export_content(result, "Blog Post", as_markdown=False)
    assert "AI Writing Assistant — Blog Post" in txt_export
    assert "Temperature: 0.8" in txt_export

    fname = build_download_filename("blog", "md")
    assert fname.startswith("ai-writing-blog-") and fname.endswith(".md")
