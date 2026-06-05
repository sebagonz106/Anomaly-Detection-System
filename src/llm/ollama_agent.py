"""
Ollama LLM provider implementation.

This module contains the concrete implementation of the LLMAgent interface for locally hosted Ollama models.

Supported models include any model exposed through the Ollama Chat API

The implementation is intentionally lightweight and focuses on:

- Reliable JSON extraction
- Retry handling
- Strong typing
- Clear error reporting
"""

from __future__ import annotations

import json
from typing import Any

import requests

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from domain.models import ExperimentSchema, Measurement, Rule

from llm.base_agent import LLMAgent
from llm.prompts import (
    build_context_extraction_prompt,
    build_rule_extraction_prompt,
    build_explanation_prompt,
)
from llm.utils import (
    LLMResponseError,
    ProviderConnectionError,
    extract_json_object,
    extract_json_array,
)


class OllamaAgent(LLMAgent):
    """
    Ollama implementation of the LLMAgent interface.

    This provider communicates with a locally running Ollama
    instance using the `/api/chat` endpoint.
    """

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        timeout_seconds: int = 120,
        max_retries: int = 3,
    ) -> None:
        """
        Initialize the Ollama provider.

        Parameters
        ----------
        model:
            Ollama model name.

        base_url:
            Ollama server URL.

        temperature:
            Sampling temperature (Low values improve JSON stability and reduce hallucinations).

        timeout_seconds:
            Maximum request duration.

        max_retries:
            Number of retries for transient failures.
        """
        super().__init__(max_retries=max_retries)

        self.model = model
        self.base_url = base_url.rstrip("/")

        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    # ------------------------------------------------------------------
    # Provider communication
    # ------------------------------------------------------------------

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Send a chat request to Ollama.

        Parameters
        ----------
        system_prompt:
            System instructions.

        user_prompt:
            User content.

        Returns
        -------
        str
            Raw model response.

        Raises
        ------
        ProviderConnectionError
            If the request fails.
        """
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
            },
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )

            response.raise_for_status()
            data = response.json()

            return data["message"]["content"]

        except requests.RequestException as exc:
            raise ProviderConnectionError(
                f"Failed to communicate with Ollama: {exc}"
            ) from exc

        except KeyError as exc:
            raise ProviderConnectionError(
                "Unexpected Ollama response format."
            ) from exc