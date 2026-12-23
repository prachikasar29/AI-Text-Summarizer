"""Provider factory backed by the PROVIDERS registry in config.py."""

from __future__ import annotations

import importlib

from config import get_api_key, get_provider_spec
from providers.base import LLMProvider, MissingAPIKeyError


def get_provider(provider_id: str, api_key: str | None = None) -> LLMProvider:
    """Instantiate a registered provider using an explicit or environment API key."""
    spec = get_provider_spec(provider_id)
    resolved_key = api_key if api_key is not None else get_api_key(provider_id)
    if not resolved_key:
        raise MissingAPIKeyError(
            f"{spec.display_name} API key is missing. Set {spec.env_var} in your "
            ".env file or environment variables, or switch to another configured provider."
        )

    module_name, class_name = spec.client_import_path.split(":", 1)
    module = importlib.import_module(module_name)
    provider_cls = getattr(module, class_name)
    return provider_cls(api_key=resolved_key)


__all__ = ["LLMProvider", "get_provider"]
