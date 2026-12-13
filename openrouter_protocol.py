"""Sanitized OpenRouter async client protocol and configuration for LLM Council."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

import httpx

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_COUNCIL_MODELS: List[str] = [
    "openai/gpt-5.1",
    "google/gemini-3-pro-preview",
    "anthropic/claude-sonnet-4.5",
    "x-ai/grok-4",
]

DEFAULT_CHAIRMAN_MODEL = "google/gemini-3-pro-preview"
DEFAULT_TITLE_MODEL = "google/gemini-2.5-flash"


@dataclass(frozen=True)
class CouncilConfig:
    """Runtime configuration for council models and OpenRouter endpoint."""

    council_models: List[str] = field(default_factory=lambda: list(DEFAULT_COUNCIL_MODELS))
    chairman_model: str = DEFAULT_CHAIRMAN_MODEL
    title_model: str = DEFAULT_TITLE_MODEL
    api_url: str = OPENROUTER_API_URL
    timeout_seconds: float = 120.0
    api_key_env: str = "OPENROUTER_API_KEY"

    def resolve_api_key(self) -> str:
        """Read the OpenRouter API key from the configured environment variable."""
        key = os.getenv(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"Missing {self.api_key_env} environment variable for OpenRouter requests."
            )
        return key


class ModelTransport(Protocol):
    """Protocol for querying single or multiple LLMs asynchronously."""

    async def query_model(
        self,
        model: str,
        messages: List[Dict[str, str]],
        timeout: float = 120.0,
    ) -> Optional[Dict[str, Any]]: ...

    async def query_models_parallel(
        self,
        models: List[str],
        messages: List[Dict[str, str]],
    ) -> Dict[str, Optional[Dict[str, Any]]]: ...


class OpenRouterClient:
    """Async HTTPX client implementing parallel OpenRouter chat completions."""

    def __init__(self, config: Optional[CouncilConfig] = None) -> None:
        self.config = config or CouncilConfig()

    async def query_model(
        self,
        model: str,
        messages: List[Dict[str, str]],
        timeout: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Query a single model via OpenRouter chat completions API."""
        api_key = self.config.resolve_api_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": model, "messages": messages}
        effective_timeout = timeout if timeout is not None else self.config.timeout_seconds

        try:
            async with httpx.AsyncClient(timeout=effective_timeout) as client:
                response = await client.post(
                    self.config.api_url,
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]
                return {
                    "content": message.get("content"),
                    "reasoning_details": message.get("reasoning_details"),
                }
        except Exception as exc:
            print(f"Error querying model {model}: {exc}")
            return None

    async def query_models_parallel(
        self,
        models: List[str],
        messages: List[Dict[str, str]],
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        """Fan out identical messages to multiple models concurrently via asyncio.gather."""
        tasks = [self.query_model(model, messages) for model in models]
        responses = await asyncio.gather(*tasks)
        return {model: response for model, response in zip(models, responses)}
