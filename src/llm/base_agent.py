"""
Base abstractions for all LLM providers.

This module defines the provider-independent interface used by the
anomaly detection platform to interact with large language models.

The platform uses a two-step LLM pipeline:

1. Experiment Context Extraction
   Infer experiment metadata and dataset schema.

2. Rule Formalization
   Convert user-defined natural language rules into structured rules
   that can be executed by the anomaly detection engine.

3. Anomaly Explanation
   Generate human-readable scientific explanations for detected
   anomalies.

Every provider implementation (Ollama, OpenAI, Anthropic, etc.)
must implement this interface.

The base class also provides common functionality shared by all
providers, such as retry handling and response validation.
"""

from __future__ import annotations

import json

from abc import ABC, abstractmethod
from time import sleep
from typing import Any

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from domain.models import ExperimentSchema, Measurement, Rule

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


class LLMAgent(ABC):
    """
    Abstract base class for all LLM providers.

    Concrete implementations are responsible for communicating
    with a specific provider API while exposing a common interface
    to the rest of the system.

    Examples
    --------
    >>> agent = OllamaAgent()
    >>> context = agent.parse_experiment_context(...)
    >>> rules = agent.parse_rules(...)
    >>> explanation = agent.explain_anomaly(...)
    """

    def __init__(
        self,
        max_retries: int = 3,
        retry_delay_seconds: float = 1.0,
    ) -> None:
        """
        Initialize common provider settings.

        Parameters
        ----------
        max_retries:
            Maximum number of attempts before a request is considered
            failed.

        retry_delay_seconds:
            Base delay used for exponential backoff.
        """
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds

    # ------------------------------------------------------------------
    # Provider communication API
    # ------------------------------------------------------------------

    @abstractmethod
    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Execute a chat request against the underlying provider.

        This method is intentionally provider-specific and must be
        implemented by subclasses.

        Parameters
        ----------
        system_prompt:
            System instructions.

        user_prompt:
            User content.

        Returns
        -------
        str
            Raw text response returned by the model.

        Raises
        ------
        ProviderConnectionError
            If communication with the provider fails.
        """
        raise NotImplementedError

    def _chat_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Execute a chat request with automatic retry handling.

        The method uses exponential backoff to reduce the impact of
        temporary network issues, provider overload, or transient
        API failures.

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
            If all retry attempts fail.
        """
        last_exception: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = self._chat(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )

                self._validate_response(response)

                return response

            except Exception as exc:
                last_exception = exc

                if attempt < self.max_retries - 1:
                    sleep(
                        self.retry_delay_seconds * (2**attempt)
                    )

        raise ProviderConnectionError(
            f"Provider request failed after "
            f"{self.max_retries} attempts."
        ) from last_exception

    # ------------------------------------------------------------------
    # Shared validation helpers
    # ------------------------------------------------------------------

    def _validate_response(self, response: Any) -> None:
        """
        Validate a provider response.

        This method performs generic validation that is applicable
        to all providers.

        Parameters
        ----------
        response:
            Raw provider response.

        Raises
        ------
        LLMResponseError
            If the response is empty or invalid.
        """
        if response is None:
            raise LLMResponseError(
                "Provider returned a null response."
            )

        if not isinstance(response, str):
            raise LLMResponseError(
                f"Expected string response, received "
                f"{type(response).__name__}."
            )

        if not response.strip():
            raise LLMResponseError(
                "Provider returned an empty response."
            )

    # ------------------------------------------------------------------
    # Step A: Context extraction
    # ------------------------------------------------------------------

    def parse_experiment_context(
        self,
        user_description: str,
        column_names: list[str],
        sample_rows: list[dict],
    ) -> dict:
        """
        Extract experiment metadata and dataset schema.

        This is the first stage of the two-step LLM pipeline.

        The model receives:

        - A textual description of the experiment.
        - Dataset column names.
        - A small sample of rows.

        The model must identify:

        - Experiment name
        - Experiment description
        - Scientific technique
        - Dataset schema
        - Key/group/order fields

        Parameters
        ----------
        user_description:
            Natural language description of the experiment.

        column_names:
            Dataset column names.

        sample_rows:
            Representative dataset samples.

        Returns
        -------
        dict
            Parsed experiment context as JSON-compatible data.
        """
        system_prompt = build_context_extraction_prompt()

        columns_formatted = ", ".join(f"{col}" for col in column_names)
        sample_rows_formatted = json.dumps(sample_rows, ensure_ascii=False, indent=2)
        user_prompt = f"""
                        EXPERIMENT DESCRIPTION
                        ----------
                        {user_description}

                        COLUMN NAMES
                        ----------------
                        {columns_formatted}

                        SAMPLE ROWS
                        ----------------
                        {sample_rows_formatted}
                    """
        
        raw_response = self._chat_with_retry(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        return extract_json_object(raw_response)

    # ------------------------------------------------------------------
    # Step B: Rule formalization
    # ------------------------------------------------------------------

    def parse_rules(
        self,
        user_rules_text: str,
        schema: ExperimentSchema,
        technique: str,
    ) -> list[dict]:
        """
        Convert natural language rules into structured rules.

        The model receives the already-discovered schema so it can
        reference actual dataset fields instead of guessing them.

        Parameters
        ----------
        user_rules_text:
            Rules described in natural language.

        schema:
            Previously inferred experiment schema.

        technique:
            Experiment type identified during Step A.

        Returns
        -------
        list[dict]
            Serialized rule definitions.
        """
        system_prompt = build_rule_extraction_prompt(
            technique=technique,
            fields=schema.fields,
        )

        raw_response = self._chat_with_retry(
            system_prompt=system_prompt,
            user_prompt=user_rules_text,
        )

        return extract_json_array(raw_response)

    # ------------------------------------------------------------------
    # Step C: Anomaly explanation
    # ------------------------------------------------------------------
    
    def explain_anomaly(
        self,
        measurement: Measurement,
        violated_rules: list[Rule],
        technique: str,
    ) -> str:
        """
        Explain why a measurement was classified as anomalous.

        The explanation should be scientifically meaningful and use
        terminology appropriate for the experiment domain.

        Parameters
        ----------
        measurement:
            Anomalous measurement.

        violated_rules:
            Rules violated by the measurement.

        technique:
            Scientific technique associated with the experiment.

        Returns
        -------
        str
            Human-readable anomaly explanation.
        """
        rules_summary = [
            {
                "id": rule.id,
                "description": rule.description,
            }
            for rule in violated_rules
        ]

        system_prompt = build_explanation_prompt(
            technique=technique,
            measurement_json=json.dumps(
                measurement.fields,
                ensure_ascii=False,
            ),
            rules_json=json.dumps(
                rules_summary,
                ensure_ascii=False,
                indent=2,
            ),
        )

        return self._chat_with_retry(
            system_prompt,
            "Explain the anomaly.",
        )