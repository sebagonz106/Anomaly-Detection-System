"""
OpenAI provider implementation.

This module contains the OpenAI-specific implementation of the LLMAgent interface.

Supported models include:

- gpt-5
- gpt-5-mini
- future GPT releases
"""

from __future__ import annotations

from openai import OpenAI

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from llm.base_agent import LLMAgent
from llm.utils import (
    ProviderConnectionError
)


class OpenAIAgent(LLMAgent):
    """
    OpenAI implementation.

    This class communicates with the OpenAI Responses API
    while exposing the provider-independent LLMAgent
    interface.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-5",
        temperature: float = 0.1,
        max_retries: int = 3,
    ) -> None:
        """
        Initialize the OpenAI provider.

        Parameters
        ----------
        api_key:
            OpenAI API key.

        model:
            OpenAI model identifier.

        temperature:
            Sampling temperature.

        max_retries:
            Retry attempts used by the base class.
        """
        super().__init__(max_retries=max_retries)

        self.model = model
        self.temperature = temperature

        self.client = OpenAI(
            api_key=api_key
        )

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Execute a chat completion using OpenAI.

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
            If communication with OpenAI fails.
        """
        try:
            response = self.client.responses.create(
                model=self.model,
                input=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
            )

            content = response.output_text

            return content

        except Exception as exc:
            raise ProviderConnectionError(
                f"Failed to communicate with OpenAI: {exc}"
            ) from exc