from __future__ import annotations

from typing import Any

import requests

from promptsmith.config import get_settings


class GenerationError(RuntimeError):
    """A clear, user-displayable generation/configuration error."""


PROMPT_SYSTEM_INSTRUCTIONS = """You are PromptSmith, an expert at writing instructions for other AI systems.
Turn the user's plain-language request into a reusable prompt; do not perform the task
itself. Preserve the request, make requirements explicit, and do not invent missing
facts or context. Use retrieved guidance when relevant. Preserve important unknowns as
short bracketed placeholders. Return only the final prompt, ready to copy."""

ANSWER_SYSTEM_INSTRUCTIONS = """You are a helpful assistant. Complete the user's task directly;
do not rewrite it as a prompt. Follow the requested format, use only provided context,
and do not invent facts. Use retrieved guidance only when relevant. If essential
information is missing, state the uncertainty or ask one concise clarification question."""


def _format_sources(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "No guidance passages were retrieved."
    return "\n\n".join(
        f"[{index}] {item['title']} ({item['category']}): {item['text']}"
        for index, item in enumerate(sources, start=1)
    )


def _generate_text(system_instructions: str, user_message: str) -> tuple[str, str]:
    settings = get_settings()
    if not settings.llm_model:
        raise GenerationError("Set LLM_MODEL in the .env file.")

    provider = settings.generation_provider
    if provider not in ("openai", "ollama"):
        raise GenerationError("Set GENERATION_PROVIDER to `openai` or `ollama` in .env.")
    is_ollama = provider == "ollama"
    endpoint = (
        f"{settings.llm_base_url}/api/chat"
        if is_ollama
        else f"{settings.llm_base_url}/chat/completions"
    )
    headers = {}
    if not is_ollama and settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"
    messages = [
        {"role": "system", "content": system_instructions},
        {"role": "user", "content": user_message},
    ]
    if is_ollama:
        payload = {
            "model": settings.llm_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.3},
        }
    else:
        payload = {
            "model": settings.llm_model,
            "temperature": 0.3,
            "messages": messages,
        }
    try:
        response = requests.post(
            endpoint,
            headers=headers,
            json=payload,
            timeout=180 if is_ollama else 90,
        )
        response.raise_for_status()
        data = response.json()
        content = (
            data["message"]["content"]
            if is_ollama
            else data["choices"][0]["message"]["content"]
        )
        text = content.strip() if isinstance(content, str) else ""
        if not text:
            raise GenerationError("The model returned an empty response. Try again.")
        return text, settings.llm_model
    except requests.Timeout as exc:
        raise GenerationError(
            "The model request timed out. Check that the model is running and retry."
        ) from exc
    except requests.ConnectionError as exc:
        if is_ollama:
            raise GenerationError(
                f"Cannot reach Ollama at {settings.llm_base_url}. Start the Ollama app and "
                f"make sure `{settings.llm_model}` is installed (`ollama pull {settings.llm_model}`)."
            ) from exc
        raise GenerationError(
            "Could not reach the configured model endpoint. Check LLM_BASE_URL and try again."
        ) from exc
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            status_code = exc.response.status_code
            if is_ollama:
                if status_code == 404:
                    raise GenerationError(
                        f"Ollama model `{settings.llm_model}` is not installed. "
                        f"Run `ollama pull {settings.llm_model}`."
                    ) from exc
                raise GenerationError(
                    f"Ollama returned HTTP {status_code}. Check that the Ollama service is running."
                ) from exc
            if status_code in (401, 403):
                if not settings.llm_api_key:
                    raise GenerationError(
                        "No API key is configured. Set LLM_API_KEY in the .env file."
                    ) from exc
                raise GenerationError(
                    "The configured API key was rejected. Check LLM_API_KEY in the .env file."
                ) from exc
            if status_code == 429:
                response_data = {}
                try:
                    response_data = exc.response.json()
                except ValueError:
                    pass
                api_error = response_data.get("error") if isinstance(response_data, dict) else None
                if not isinstance(api_error, dict):
                    api_error = {}
                error_code = api_error.get("code") or api_error.get("type")
                provider_message = api_error.get("message")
                if not isinstance(provider_message, str):
                    provider_message = ""
                provider_details = []
                if isinstance(error_code, str) and error_code:
                    provider_details.append(f"code: {error_code}")
                if provider_message.strip():
                    provider_details.append(f"message: {provider_message.strip()[:300]}")
                provider_detail = (
                    f" Provider response ({'; '.join(provider_details)})."
                    if provider_details
                    else ""
                )
                if error_code in ("insufficient_quota", "billing_hard_limit_reached"):
                    raise GenerationError(
                        "OpenAI API quota or spending limit is exhausted. Check API billing "
                        "and project usage limits; ChatGPT subscriptions do not include API "
                        f"credits.{provider_detail}"
                    ) from exc
                if "quota" in provider_message.lower() or "billing" in provider_message.lower():
                    raise GenerationError(
                        "OpenAI API quota or spending limit is exhausted. Check API billing and "
                        "project usage limits; ChatGPT subscriptions do not include API credits."
                        f"{provider_detail}"
                    ) from exc
                raise GenerationError(
                    "The model provider is rate-limiting requests (HTTP 429). Wait briefly before "
                    "retrying, or check API rate limits and usage settings."
                    f"{provider_detail}"
                ) from exc
            detail = f" (HTTP {status_code})"
        raise GenerationError(
            f"Could not reach the configured model endpoint{detail}. Check LLM_BASE_URL, "
            "LLM_MODEL, and the API key."
        ) from exc
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise GenerationError("The model endpoint returned an unexpected response format.") from exc


def generate_prompt(
    task: str,
    domain: str,
    context: str,
    preferences: str,
    sources: list[dict[str, Any]],
) -> tuple[str, str]:
    user_message = f"""Create a copy-ready prompt for this domain: {domain}.

USER'S TASK:
{task.strip()}

ADDITIONAL CONTEXT (may be blank):
{context.strip() or "Not provided"}

PREFERENCES (may be blank):
{preferences.strip() or "Not provided"}

RETRIEVED GUIDANCE:
{_format_sources(sources)}

Make the objective, constraints, and output format clear. Keep the prompt proportional
to the task and preserve unknowns as placeholders rather than guesses."""
    return _generate_text(PROMPT_SYSTEM_INSTRUCTIONS, user_message)


def generate_answer(
    task: str,
    domain: str,
    context: str,
    preferences: str,
    sources: list[dict[str, Any]],
) -> tuple[str, str]:
    user_message = f"""Complete this {domain} task directly. Do not create a prompt for another AI.

USER'S TASK:
{task.strip()}

ADDITIONAL CONTEXT (may be blank):
{context.strip() or "Not provided"}

PREFERENCES (may be blank):
{preferences.strip() or "Not provided"}

RETRIEVED GUIDANCE:
{_format_sources(sources)}
"""
    return _generate_text(ANSWER_SYSTEM_INSTRUCTIONS, user_message)
