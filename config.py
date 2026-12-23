"""Central configuration, environment loading, and provider/model registries."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

# Load variables from .env without overriding already-exported environment variables.
load_dotenv(override=False)

# --- Temperature UI bounds ---
TEMPERATURE_MIN: float = 0.0
TEMPERATURE_MAX: float = 2.0
TEMPERATURE_STEP: float = 0.1

# --- Network, retry, and validation defaults ---
REQUEST_TIMEOUT_SECONDS: float = 60.0
MAX_RETRIES: int = 2
RETRY_BACKOFF_BASE_SECONDS: float = 1.0
MAX_TOTAL_INPUT_CHARS: int = 24_000

# --- Social platform character limits (verified standard limits) ---
SOCIAL_PLATFORM_LIMITS: dict[str, int] = {
    "X": 280,
    "LinkedIn": 3000,
    "Instagram": 2200,
}


@dataclass(frozen=True)
class ProviderSpec:
    """Registry entry describing an LLM provider backend."""

    provider_id: str
    display_name: str
    env_var: str
    client_import_path: str  # "module.path:ClassName"
    default_model_id: str
    docs_url: str


@dataclass(frozen=True)
class ModelSpec:
    """Registry entry describing a specific model and its parameter rules."""

    model_id: str
    provider: str
    display_name: str
    supports_temperature: bool
    min_temperature: float = TEMPERATURE_MIN
    max_temperature: float = TEMPERATURE_MAX
    required_extra_params: dict[str, Any] = field(default_factory=dict)
    temperature_note: str = ""
    status_note: str = ""
    recommended_default: bool = False

    def copy_extra_params(self) -> dict[str, Any]:
        """Return a deep copy of required extra parameters to avoid mutation."""
        return copy.deepcopy(self.required_extra_params)


# Adding a third provider requires:
# 1. One new provider file under providers/ implementing LLMProvider.
# 2. One entry in PROVIDERS and one or more entries in MODEL_REGISTRY below.
PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        provider_id="openai",
        display_name="OpenAI (Responses API)",
        env_var="OPENAI_API_KEY",
        client_import_path="providers.openai_client:OpenAIProvider",
        default_model_id="gpt-6-luna",
        docs_url="https://platform.openai.com/docs/models",
    ),
    "gemini": ProviderSpec(
        provider_id="gemini",
        display_name="Google Gemini",
        env_var="GEMINI_API_KEY",
        client_import_path="providers.gemini_client:GeminiProvider",
        default_model_id="gemini-3.1-flash-lite",
        docs_url="https://ai.google.dev/gemini-api/docs/models",
    ),
}


# Model capability metadata verified against official docs (December 2026):
# - OpenAI gpt-6-luna honors `temperature` when `reasoning.effort` is "none".
# - OpenAI gpt-6.2-sol and gpt-6.3-astra disallow reasoning effort "none" and
#   reject custom `temperature` with HTTP 400.
# - Google Gemini 3.x+ models (including gemini-3.1-flash-lite,
#   gemini-3.5-flash-lite, gemini-3.8-flash) deprecate and silently ignore
#   `temperature`, `top_p`, and `top_k` (falling back to fixed defaults).
#   No currently active, non-rerouted Gemini GA model honors custom temperature.
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "gpt-6-luna": ModelSpec(
        model_id="gpt-6-luna",
        provider="openai",
        display_name="gpt-6-luna (default)",
        supports_temperature=True,
        min_temperature=0.0,
        max_temperature=2.0,
        required_extra_params={"reasoning": {"effort": "none"}},
        status_note="Uses reasoning effort 'none' so custom temperature is honored.",
        recommended_default=True,
    ),
    "gpt-6.2-sol": ModelSpec(
        model_id="gpt-6.2-sol",
        provider="openai",
        display_name="gpt-6.2-sol",
        supports_temperature=False,
        min_temperature=0.0,
        max_temperature=2.0,
        required_extra_params={"reasoning": {"effort": "medium"}},
        temperature_note=(
            "gpt-6.2-sol enforces active reasoning and rejects custom temperature "
            "values (HTTP 400). Temperature is omitted from API requests."
        ),
        status_note="Uses reasoning effort 'medium'.",
    ),
    "gpt-6.3-astra": ModelSpec(
        model_id="gpt-6.3-astra",
        provider="openai",
        display_name="gpt-6.3-astra",
        supports_temperature=False,
        min_temperature=0.0,
        max_temperature=2.0,
        required_extra_params={"reasoning": {"effort": "medium"}},
        temperature_note=(
            "gpt-6.3-astra enforces active reasoning and rejects custom temperature "
            "values (HTTP 400). Temperature is omitted from API requests."
        ),
        status_note="Uses reasoning effort 'medium'.",
    ),
    "gemini-3.1-flash-lite": ModelSpec(
        model_id="gemini-3.1-flash-lite",
        provider="gemini",
        display_name="gemini-3.1-flash-lite (default)",
        supports_temperature=False,
        min_temperature=0.0,
        max_temperature=2.0,
        required_extra_params={},
        temperature_note=(
            "Google deprecates custom temperature on Gemini 3.x+ models; the API "
            "silently ignores it and uses its internal default. Temperature is not sent."
        ),
        status_note=(
            "GA active; scheduled shutdown May 7, 2027 "
            "(recommended replacement: gemini-3.5-flash-lite)."
        ),
        recommended_default=True,
    ),
    "gemini-3.5-flash-lite": ModelSpec(
        model_id="gemini-3.5-flash-lite",
        provider="gemini",
        display_name="gemini-3.5-flash-lite",
        supports_temperature=False,
        min_temperature=0.0,
        max_temperature=2.0,
        required_extra_params={},
        temperature_note=(
            "Google deprecates custom temperature on Gemini 3.x+ models; the API "
            "silently ignores it and uses its internal default. Temperature is not sent."
        ),
        status_note="Current recommended low-latency replacement for gemini-3.1-flash-lite.",
    ),
    "gemini-3.8-flash": ModelSpec(
        model_id="gemini-3.8-flash",
        provider="gemini",
        display_name="gemini-3.8-flash",
        supports_temperature=False,
        min_temperature=0.0,
        max_temperature=2.0,
        required_extra_params={},
        temperature_note=(
            "Google deprecates custom temperature on Gemini 3.x+ models; the API "
            "silently ignores it and uses its internal default. Temperature is not sent."
        ),
        status_note="Higher-capability Gemini 3.x Flash model.",
    ),
    
    "my-new-model": ModelSpec(
        model_id="my-new-model",
        provider="openai",
        display_name="my-new-model",
        supports_temperature=False,
        required_extra_params={"reasoning": {"effort": "medium"}},
        temperature_note="Explain why temperature is disabled.",
    )
}


def get_provider_spec(provider_id: str) -> ProviderSpec:
    """Return provider metadata for the given provider ID."""
    if provider_id not in PROVIDERS:
        raise KeyError(f"Unknown provider: {provider_id!r}")
    return PROVIDERS[provider_id]


def get_model_spec(model_id: str) -> ModelSpec:
    """Return model metadata for the given model ID."""
    if model_id not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model: {model_id!r}")
    return MODEL_REGISTRY[model_id]


def get_models_for_provider(provider_id: str) -> list[ModelSpec]:
    """Return all registered models belonging to a provider."""
    get_provider_spec(provider_id)
    return [spec for spec in MODEL_REGISTRY.values() if spec.provider == provider_id]


def get_default_model_id(provider_id: str) -> str:
    """Return the default model ID for a provider."""
    return get_provider_spec(provider_id).default_model_id


def get_api_key(provider_id: str) -> str | None:
    """Read a provider API key from environment variables only. Never logs the value."""
    spec = get_provider_spec(provider_id)
    value = os.getenv(spec.env_var, "").strip()
    return value or None


def is_provider_configured(provider_id: str) -> bool:
    """Return True when the provider's environment variable contains a non-empty key."""
    return get_api_key(provider_id) is not None


def describe_temperature(value: float) -> str:
    """Return a plain-language hint describing the temperature setting."""
    if value <= 0.2:
        return "Very focused and consistent — best for technical explanations and accuracy."
    if value <= 0.5:
        return "Balanced and reliable — good for emails and structured drafts."
    if value <= 0.9:
        return "Expressive and varied — well-suited for blogs and social posts."
    if value <= 1.4:
        return "Creative and exploratory — more surprising phrasing, less predictable."
    return "Highly experimental — may drift off-topic or become less coherent."
