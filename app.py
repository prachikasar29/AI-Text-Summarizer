"""Streamlit UI for the AI Writing Assistant (presentation layer only)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import (
    PROVIDERS,
    REQUEST_TIMEOUT_SECONDS,
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
    TEMPERATURE_STEP,
    ModelSpec,
    describe_temperature,
    get_models_for_provider,
    get_provider_spec,
    is_provider_configured,
)
from formatting import (
    build_download_filename,
    build_export_content,
    format_temperature_display,
    format_usage_summary,
    parse_social_variants,
)
from providers import get_provider
from providers.base import GenerationRequest, GenerationResult, ProviderError
from templates import TASK_TEMPLATES, FieldSpec, TemplateValidationError, render_prompt


def _init_session_state() -> None:
    """Initialize persistent UI state so output survives widget changes."""
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_task_label" not in st.session_state:
        st.session_state["last_task_label"] = ""
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None
    if "active_task_id" not in st.session_state:
        first_task_id = next(iter(TASK_TEMPLATES))
        default_temp = TASK_TEMPLATES[first_task_id].default_temperature
        st.session_state["active_task_id"] = first_task_id
        st.session_state["temperature_value"] = default_temp
        st.session_state["temperature_slider"] = default_temp


def _render_sidebar() -> tuple[str, ModelSpec, str, float | None]:
    """Render provider, model, task, and temperature controls in the sidebar."""
    with st.sidebar:
        st.header("Settings")

        provider_ids = list(PROVIDERS.keys())
        configured_map = {pid: is_provider_configured(pid) for pid in provider_ids}

        if not any(configured_map.values()):
            st.warning(
                "No API keys detected. Add `OPENAI_API_KEY` and/or `GEMINI_API_KEY` "
                "to `.env` or your environment variables."
            )

        provider_id = st.selectbox(
            "Provider",
            options=provider_ids,
            format_func=lambda pid: (
                f"{PROVIDERS[pid].display_name} "
                f"({'Key set' if configured_map[pid] else 'Key missing'})"
            ),
            key="provider_select",
        )
        provider_spec = get_provider_spec(provider_id)

        models = get_models_for_provider(provider_id)
        model_ids = [m.model_id for m in models]
        model_map = {m.model_id: m for m in models}
        default_idx = (
            model_ids.index(provider_spec.default_model_id)
            if provider_spec.default_model_id in model_ids
            else 0
        )

        selected_model_id = st.selectbox(
            "Model",
            options=model_ids,
            index=default_idx,
            format_func=lambda mid: model_map[mid].display_name,
            key=f"model_select_{provider_id}",
        )
        model = model_map[selected_model_id]

        if model.status_note:
            st.caption(model.status_note)

        st.divider()

        task_ids = list(TASK_TEMPLATES.keys())
        task_id = st.selectbox(
            "Writing Task",
            options=task_ids,
            format_func=lambda tid: TASK_TEMPLATES[tid].label,
            key="task_select",
        )
        task = TASK_TEMPLATES[task_id]

        # Reset the temperature slider whenever the user switches tasks.
        if st.session_state["active_task_id"] != task_id:
            st.session_state["active_task_id"] = task_id
            st.session_state["temperature_value"] = task.default_temperature
            st.session_state["temperature_slider"] = task.default_temperature

        # Restore slider value if Streamlit cleared the unmounted widget key.
        if "temperature_slider" not in st.session_state:
            st.session_state["temperature_slider"] = float(
                st.session_state.get("temperature_value", task.default_temperature)
            )

        st.divider()
        st.subheader("Creativity (Temperature)")

        if model.supports_temperature:
            temp_value = float(
                st.slider(
                    "Temperature",
                    min_value=TEMPERATURE_MIN,
                    max_value=TEMPERATURE_MAX,
                    step=TEMPERATURE_STEP,
                    key="temperature_slider",
                    help=(
                        "Lower values produce focused, predictable writing. "
                        "Higher values encourage more variety and creativity."
                    ),
                )
            )
            st.session_state["temperature_value"] = temp_value
            st.caption(describe_temperature(temp_value))
            st.caption(
                f"Default for **{task.label}**: `{task.default_temperature:.1f}`"
            )
            effective_temp: float | None = temp_value
        else:
            st.slider(
                "Temperature (disabled for this model)",
                min_value=TEMPERATURE_MIN,
                max_value=TEMPERATURE_MAX,
                step=TEMPERATURE_STEP,
                value=float(
                    st.session_state.get("temperature_value", task.default_temperature)
                ),
                disabled=True,
                help=model.temperature_note,
            )
            st.info(model.temperature_note)
            effective_temp = None

        st.divider()
        st.caption(
            "API keys are loaded from `.env` or environment variables only. "
            "They are never logged or displayed."
        )

    return provider_id, model, task_id, effective_temp


def _render_field(task_id: str, spec: FieldSpec) -> Any:
    """Render a single typed input widget defined by a TaskTemplate."""
    label = spec.label if spec.required else f"{spec.label}"
    widget_key = f"input_{task_id}_{spec.name}"

    if spec.field_type == "text":
        return st.text_input(
            label,
            value=str(spec.default),
            placeholder=spec.placeholder,
            help=spec.help_text or None,
            max_chars=spec.max_chars,
            key=widget_key,
        )
    if spec.field_type == "textarea":
        return st.text_area(
            label,
            value=str(spec.default),
            placeholder=spec.placeholder,
            help=spec.help_text or None,
            height=spec.height or 140,
            max_chars=spec.max_chars,
            key=widget_key,
        )
    if spec.field_type == "number":
        return st.number_input(
            label,
            min_value=spec.min_value,
            max_value=spec.max_value,
            value=int(spec.default),
            step=spec.step or 1,
            help=spec.help_text or None,
            key=widget_key,
        )
    if spec.field_type == "select":
        options = list(spec.options)
        default_idx = options.index(spec.default) if spec.default in options else 0
        return st.selectbox(
            label,
            options=options,
            index=default_idx,
            help=spec.help_text or None,
            key=widget_key,
        )
    raise ValueError(f"Unsupported field type: {spec.field_type!r}")


def _render_social_char_checks(result: GenerationResult) -> None:
    """Display exact Python character counts and over-limit flags for social posts."""
    if not result.platform:
        return

    checks = parse_social_variants(result.text, result.platform)
    if not checks:
        return

    st.subheader(f"Character Limit Check ({result.platform})")
    for check in checks:
        if check.exceeds_limit:
            st.error(
                f"**{check.heading}:** {check.char_count:,} / {check.limit:,} chars — "
                f"exceeds limit by **{check.overflow:,}** character(s)."
            )
        else:
            remaining = check.limit - check.char_count
            st.success(
                f"**{check.heading}:** {check.char_count:,} / {check.limit:,} chars "
                f"({remaining:,} remaining)."
            )


def _render_output_panel(result: GenerationResult, task_label: str) -> None:
    """Render metadata, truncation warning, formatted output, copy view, and downloads."""
    st.divider()
    st.subheader("Generated Output")

    if result.truncated:
        st.warning(
            "This response was cut off because it reached the task's output token "
            "limit. Try shortening your input or splitting the request into smaller parts."
        )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Provider", PROVIDERS[result.provider].display_name.split(" (")[0])
    col2.metric("Model", result.model_id)
    col3.metric("Temperature", format_temperature_display(result.temperature_used))
    col4.metric("Time Taken", f"{result.elapsed_seconds:.2f}s")
    total_tokens = (
        f"{result.usage.total_tokens:,}"
        if result.usage.total_tokens is not None
        else "N/A"
    )
    col5.metric("Total Tokens", total_tokens)

    st.caption(f"Token breakdown: {format_usage_summary(result.usage)}")

    _render_social_char_checks(result)

    tab_rendered, tab_raw = st.tabs(["Rendered Markdown", "Raw Text & Copy"])
    with tab_rendered:
        st.markdown(result.text)
    with tab_raw:
        st.caption("Use the copy icon in the top-right corner of the box below.")
        st.code(result.text, language="markdown")

    dl_col1, dl_col2, _ = st.columns([1, 1, 3])
    dl_col1.download_button(
        label="Download .md",
        data=build_export_content(result, task_label, as_markdown=True),
        file_name=build_download_filename(result.task_id or "output", "md"),
        mime="text/markdown",
        use_container_width=True,
    )
    dl_col2.download_button(
        label="Download .txt",
        data=build_export_content(result, task_label, as_markdown=False),
        file_name=build_download_filename(result.task_id or "output", "txt"),
        mime="text/plain",
        use_container_width=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="AI Writing Assistant",
        page_icon="✍️",
        layout="wide",
    )
    _init_session_state()

    st.title("AI Writing Assistant")
    st.caption(
        "Generate structured blogs, emails, static code explanations, and "
        "platform-checked social posts with OpenAI or Google Gemini."
    )

    provider_id, model, task_id, effective_temp = _render_sidebar()
    task = TASK_TEMPLATES[task_id]

    st.subheader(task.label)
    st.caption(f"{task.description}  \n**Expected format:** {task.output_format}")

    if not is_provider_configured(provider_id):
        spec = get_provider_spec(provider_id)
        st.warning(
            f"**{spec.display_name}** is selected, but `{spec.env_var}` is not set. "
            "Add it to your `.env` file or pick another configured provider in the sidebar."
        )

    with st.form(key=f"task_form_{task_id}"):
        input_values: dict[str, Any] = {}
        for field_spec in task.fields:
            input_values[field_spec.name] = _render_field(task_id, field_spec)

        submitted = st.form_submit_button("Generate", type="primary")

    stream_placeholder = st.empty()

    if submitted:
        try:
            rendered = render_prompt(task_id, input_values)
        except TemplateValidationError as exc:
            st.session_state["last_error"] = "\n".join(
                f"- {message}" for message in exc.errors
            )
        else:
            try:
                provider = get_provider(provider_id)
                request = GenerationRequest(
                    model=model,
                    system_instruction=rendered.system_instruction,
                    user_prompt=rendered.user_prompt,
                    max_output_tokens=rendered.max_output_tokens,
                    temperature=effective_temp,
                    timeout_seconds=REQUEST_TIMEOUT_SECONDS,
                    task_id=rendered.task_id,
                    platform=rendered.platform,
                )

                chunks: list[str] = []
                final_result: GenerationResult | None = None

                with stream_placeholder.container():
                    st.info("Generating response...")
                    live_output = st.empty()
                    for event in provider.stream_with_retry(request):
                        if event.type == "delta" and event.text:
                            chunks.append(event.text)
                            live_output.markdown("".join(chunks))
                        elif event.type == "completed":
                            final_result = event.result

                stream_placeholder.empty()

                if final_result is None:
                    raise ProviderError(
                        "The provider stream ended without returning a completed response."
                    )

                st.session_state["last_result"] = final_result
                st.session_state["last_task_label"] = rendered.task_label
                st.session_state["last_error"] = None
            except ProviderError as exc:
                stream_placeholder.empty()
                st.session_state["last_error"] = exc.user_message
            except Exception:
                stream_placeholder.empty()
                st.session_state["last_error"] = (
                    "An unexpected error occurred while generating your draft. "
                    "Please verify your configuration and try again."
                )

    if st.session_state["last_error"]:
        st.error(st.session_state["last_error"])

    if st.session_state["last_result"] is not None:
        _render_output_panel(
            st.session_state["last_result"],
            st.session_state["last_task_label"],
        )


if __name__ == "__main__":
    main()
