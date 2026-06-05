"""
Anthropic Claude provider implementation.

This module contains the Anthropic-specific implementation of the LLMAgent interface.

Supported models include:

- claude-sonnet-4
- claude-sonnet-4.5
- claude-opus
- future Claude releases
"""

from __future__ import annotations

import anthropic

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from llm.base_agent import LLMAgent
from llm.utils import (
    ProviderConnectionError,
)


class AnthropicAgent(LLMAgent):
    """
    Anthropic Claude implementation.

    This class communicates with Anthropic's Messages API while
    exposing the provider-independent LLMAgent interface.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4",
        max_tokens: int = 4096,
        temperature: float = 0.1,
        max_retries: int = 3,
    ) -> None:
        """
        Initialize the Anthropic provider.

        Parameters
        ----------
        api_key:
            Anthropic API key.

        model:
            Claude model identifier.

        max_tokens:
            Maximum number of generated tokens.

        temperature:
            Sampling temperature.

        max_retries:
            Retry attempts used by the base class.
        """
        super().__init__(max_retries=max_retries)

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

        self.client = anthropic.Anthropic(
            api_key=api_key
        )

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Execute a chat completion using Claude.

        Parameters
        ----------
        system_prompt:
            System instructions.

        user_prompt:
            User message.

        Returns
        -------
        str
            Model response text.

        Raises
        ------
        ProviderConnectionError
            If communication with Anthropic fails.
        """
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": user_prompt,
                    }
                ],
            )

            if not response.content:
                raise ProviderConnectionError(
                    "Anthropic returned an empty response."
                )

            text_parts: list[str] = []

            for block in response.content:
                if getattr(block, "type", None) == "text":
                    text = getattr(block, "text", None)

                    if text:
                        text_parts.append(text)

            return "\n".join(text_parts)

        except Exception as exc:
            raise ProviderConnectionError(
                f"Failed to communicate with Anthropic: {exc}"
            ) from exc