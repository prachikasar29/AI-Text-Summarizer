# AI Writing Assistant

A Streamlit web application for drafting **blog posts**, **emails**, **static code explanations**, and **platform-checked social media posts** using either the **OpenAI Responses API** or the **Google Gemini Developer API** (`google-genai`).

## Features

- **Dual-provider support** via a single `LLMProvider` interface (`providers/base.py`): runs with both keys or just one key set.
- **Model-aware temperature handling:** slider (`0.0`–`2.0`, step `0.1`) with plain-language hints, task-specific defaults that reset on task switch (`blog`: `0.8`, `email`: `0.4`, `code_explanation`: `0.2`, `social`: `0.9`), and automatic disabling + parameter omission whenever a model does not honor `temperature`.
- **Prompt-injection & anti-hallucination guardrails:** user inputs are escaped and wrapped in clear XML-style delimiter tags, treated strictly as data, and outputs are instructed to use `[brackets]` instead of inventing facts, stats, quotes, or names.
- **Live streaming output** with rendered Markdown, raw-text copy view, `.md` and `.txt` downloads, token usage, elapsed time, and truncation warnings.
- **Python social post character checker:** parses variants and flags any exceeding platform limits (`X`: 280, `LinkedIn`: 3000, `Instagram`: 2200).
- **Resilient error handling:** strict timeouts, up to 2 exponential-backoff retries for transient errors only (never after partial text is streamed), and clear user-facing error messages with no raw tracebacks.

## Model & Temperature Verification (December 2026)

Checked against the current official OpenAI and Google Gemini documentation:

| Provider | Model ID | `supports_temperature` | Extra Params Sent | Notes |
| --- | --- | --- | --- | --- |
| OpenAI | `gpt-6-luna` (default) | **Yes** (`0.0`–`2.0`) | `reasoning: {"effort": "none"}` | Honors `temperature` when `reasoning.effort` is `"none"`. |
| OpenAI | `gpt-6.2-sol` | **No** (omitted) | `reasoning: {"effort": "medium"}` | Rejects `"none"` effort and rejects custom `temperature` (HTTP 400). |
| OpenAI | `gpt-6.3-astra` | **No** (omitted) | `reasoning: {"effort": "medium"}` | Rejects `"none"` effort and rejects custom `temperature` (HTTP 400). |
| Gemini | `gemini-3.1-flash-lite` (default) | **No** (omitted) | None | GA is active with a scheduled shutdown on **May 7, 2027** (recommended replacement: `gemini-3.5-flash-lite`). Preview ID is already shut down. Google's current docs mark `temperature`, `top_p`, and `top_k` as deprecated and silently ignored on Gemini 3.x+ models. |
| Gemini | `gemini-3.5-flash-lite` | **No** (omitted) | None | Recommended replacement for `gemini-3.1-flash-lite`; ignores custom `temperature`. |
| Gemini | `gemini-3.8-flash` | **No** (omitted) | None | Higher-capability Gemini 3.x Flash model; ignores custom `temperature`. |

> **Important Gemini note:** On the Gemini Developer API, legacy Gemini 2.5 models were deprecated in November 2026 and auto-rerouted to Gemini 3.5/3.8 starting December 1, 2026. Because no active, non-rerouted Gemini GA model currently honors custom `temperature`, the app accurately sets `supports_temperature=False` for Gemini models, disables the slider, explains why, and omits the parameter rather than showing a control that has no effect.

## File Structure

```text
ai-writing-assistant/
├── app.py                        # Streamlit UI only
├── config.py                     # Env loading, constants, provider & model registries
├── templates.py                  # Task templates, validation, delimiter escaping
├── formatting.py                 # Social char checks, usage formatting, .md/.txt export
├── providers/
│   ├── __init__.py               # Registry-backed provider factory
│   ├── base.py                   # LLMProvider ABC, errors, retry logic
│   ├── openai_client.py          # OpenAI Responses API streaming client
│   └── gemini_client.py          # Google Gemini (google-genai) streaming client
├── tests/
│   ├── __init__.py
│   ├── test_templates.py
│   ├── test_providers.py
│   └── test_formatting_and_config.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

### 1. Prerequisites
- Python **3.11+** recommended (also compatible with Python 3.10).
- At least one API key:
  - **OpenAI:** Create a key at https://platform.openai.com/api-keys
  - **Google Gemini:** Create a key in Google AI Studio at https://aistudio.google.com/apikey

### 2. Install dependencies

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in one or both keys:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=your_openai_key_here
GEMINI_API_KEY=your_gemini_key_here
```

Keys are read exclusively from `.env` or process environment variables (`override=False`). They are never hard-coded, logged, or displayed in the UI.

## Running the App & Tests

```bash
# Run unit tests (no real API calls)
pytest -v

# Start the Streamlit web app
streamlit run app.py
```

## Extending the App

### Add a new model
Add one `ModelSpec` entry to `MODEL_REGISTRY` in `config.py`:

```python
"my-new-model": ModelSpec(
    model_id="my-new-model",
    provider="openai",
    display_name="my-new-model",
    supports_temperature=False,
    required_extra_params={"reasoning": {"effort": "medium"}},
    temperature_note="Explain why temperature is disabled.",
)
```

### Add a third provider
1. Create `providers/my_provider_client.py` implementing `LLMProvider` (specifically `_stream_once`).
2. Add a `ProviderSpec` entry to `PROVIDERS` in `config.py` pointing `client_import_path` to `"providers.my_provider_client:MyProvider"`, and add its model(s) to `MODEL_REGISTRY`.

No changes are required in `app.py` or `providers/__init__.py`.

### Add a new writing task
Add a new `TaskTemplate` entry to `TASK_TEMPLATES` in `templates.py` with typed `FieldSpec` items, a `system_instruction` that appends `_SHARED_SAFETY_AND_GROUNDING`, a delimited `user_template`, a `default_temperature`, and `max_output_tokens`. `app.py` picks it up automatically.
