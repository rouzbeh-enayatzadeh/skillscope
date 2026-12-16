"""Shared chat-model setup (copied from the bootcamp project ds-ai-agent).

Only change: the .env file is read from the Skillscope project folder (one level above src/).
Save this file as src/llm_config.py.
"""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import SecretStr

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

PROVIDERS = {
    "groq": ("groq", "openai/gpt-oss-20b"),
    "mistral": ("mistralai", "ministral-14b-latest"),
    "openrouter": ("openrouter", "google/gemma-4-26b-a4b-it:free"),
    "google": ("google_genai", "gemma-4-26b-a4b-it"),
}


def create_chat_model(
    *, temperature: float = 0, max_tokens: int = 1024, reasoning_effort: str | None = None
) -> BaseChatModel:
    """Select only the requested provider and its own key, without API calls.

    reasoning_effort ("low", "medium", "high"; Groq only): how much the reasoning model
    (gpt-oss) thinks before answering. Reasoning tokens count against max_tokens, so long
    answers such as cover letters need "low", or the answer is cut off (finish_reason "length")."""
    name = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of: {', '.join(PROVIDERS)}")
    key = os.getenv(f"{name.upper()}_API_KEY", "").strip()
    if not key:
        raise ValueError(f"Set {name.upper()}_API_KEY in .env for LLM_PROVIDER={name}")
    adapter, default = PROVIDERS[name]
    model = os.getenv(f"{name.upper()}_MODEL", default)
    options: dict[str, Any] = {}
    if name == "openrouter":
        fallback = os.getenv("OPENROUTER_FALLBACK_MODEL", "openrouter/free").strip()
        options = {
            "model_kwargs": {
                "retries": None,
                "models": [model, fallback] if fallback else None,
            },
            "openrouter_provider": {"require_parameters": True},
        }
    elif name == "google":
        options = {"vertexai": False}
    elif name == "groq" and reasoning_effort:
        options = {"reasoning_effort": reasoning_effort}
    return init_chat_model(
        model=model,
        model_provider=adapter,
        api_key=SecretStr(key),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=30000 if name == "openrouter" else 30,
        max_retries=0,
        **options,
    )


def validate_response(message: BaseMessage) -> BaseMessage:
    """Reject incomplete or empty final answers before parsing away metadata."""
    reason = message.response_metadata.get("finish_reason")
    if str(reason).lower() != "stop":
        raise ValueError(f"Incomplete provider response: {reason}")
    if not message.text.strip():
        raise ValueError("The provider returned no answer text")
    return message


def response_text(message: BaseMessage) -> str:
    """Return only visible answer text, never reasoning or other content blocks."""
    return validate_response(message).text
