"""
Shared utility functions and exceptions for LLM providers.

This module contains provider-independent helpers used by all
LLM integrations (Ollama, OpenAI, Anthropic, etc.).

Responsibilities
----------------
1. Define a common exception hierarchy.
2. Clean model responses.
3. Extract and validate structured JSON outputs.

The functions in this module are intentionally generic and should
not depend on any specific provider implementation.
"""

from __future__ import annotations

import json
import re
from typing import Any


# ============================================================================
# Exception hierarchy
# ============================================================================

class LLMResponseError(RuntimeError):
    """
    Base exception for all LLM-related failures.

    This exception represents situations where the model response
    cannot be used by the application.

    Examples
    --------
    - Empty response
    - Invalid response format
    - Missing expected content
    """

    pass


class JSONParsingError(LLMResponseError):
    """
    Raised when a JSON response cannot be extracted or parsed.

    Examples
    --------
    - Malformed JSON
    - Truncated JSON
    - Non-JSON output when JSON was expected
    """

    pass


class ProviderConnectionError(LLMResponseError):
    """
    Raised when communication with an LLM provider fails.

    Examples
    --------
    - Network timeout
    - Connection refused
    - Authentication errors
    - Provider unavailable
    """

    pass


# ============================================================================
# Text cleaning utilities
# ============================================================================
def _find_json_start(text: str) -> int:
    """
    Locate the starting index of the first JSON structure in text.

    This function searches for the first occurrence of either '{' or '['
    that indicates the beginning of a JSON object or array.

    Parameters
    ----------
    text:
        Input string potentially containing JSON.
    Returns
    -------
    int
        Index of the first JSON structure, or -1 if none found.
    """

    object_start = text.find("{")
    array_start = text.find("[")

    starts = [
        pos
        for pos in (object_start, array_start)
        if pos != -1
    ]

    if not starts:
        raise JSONParsingError(
            "No JSON object or array found in model response."
        )

    return min(starts)

def normalize_response(text: str) -> str:
    """
    Extract the first JSON structure from a model response.

    Large language models frequently return valid JSON surrounded by
    explanatory text, markdown, or code fences. This function attempts
    to locate the first JSON object or array and returns only that
    portion of the response.

    Examples
    --------
    Input:

        Here is the generated schema:

        ```json
        {
          "name": "Proteomics Experiment"
        }
        ```

    Output:

        {
          "name": "Proteomics Experiment"
        }

    Parameters
    ----------
    text:
        Raw model output.

    Returns
    -------
    str
        Candidate JSON string.

    Raises
    ------
    JSONParsingError
        If no JSON structure can be located.
    """
    text = text.strip()

    start = _find_json_start(text)

    decoder = json.JSONDecoder()

    try:
        _, end = decoder.raw_decode(text[start:])
        return text[start:start + end]

    except json.JSONDecodeError as exc:
        raise JSONParsingError(
            f"Unable to extract JSON structure: {exc}"
        ) from exc


# ============================================================================
# JSON extraction utilities
# ============================================================================

def safe_json_loads(text: str) -> Any:
    """
    Parse JSON and raise a domain-specific exception on failure.

    Parameters
    ----------
    text:
        JSON string.

    Returns
    -------
    Any
        Parsed Python object.

    Raises
    ------
    JSONParsingError
        If parsing fails.
    """
    try:
        return json.loads(text)

    except json.JSONDecodeError as exc:
        raise JSONParsingError(
            f"Invalid JSON response: {exc}"
        ) from exc


def extract_json(text: str) -> Any:
    """
    Extract and parse JSON from a model response.

    This is the main utility function used throughout the
    LLM pipeline.

    It handles common model behaviors such as wrapping JSON
    inside Markdown code fences.

    Parameters
    ----------
    text:
        Raw model output.

    Returns
    -------
    Any
        Parsed JSON object.

    Raises
    ------
    JSONParsingError
        If JSON extraction or parsing fails.

    Examples
    --------
    >>> extract_json('{"a": 1}')
    {'a': 1}

    >>> extract_json('```json\\n{"a": 1}\\n```')
    {'a': 1}
    """
    cleaned = normalize_response(text)
    return safe_json_loads(cleaned)


def extract_json_object(text: str) -> dict:
    """
    Extract a JSON object and verify its type.

    Parameters
    ----------
    text:
        Raw model output.

    Returns
    -------
    dict
        Parsed JSON object.

    Raises
    ------
    JSONParsingError
        If the response is not a JSON object.
    """
    data = extract_json(text)

    if not isinstance(data, dict):
        raise JSONParsingError(
            f"Expected JSON object, received "
            f"{type(data).__name__}."
        )

    return data


def extract_json_array(text: str) -> list:
    """
    Extract a JSON array and verify its type.

    Parameters
    ----------
    text:
        Raw model output.

    Returns
    -------
    list
        Parsed JSON array.

    Raises
    ------
    JSONParsingError
        If the response is not a JSON array.
    """
    data = extract_json(text)

    if not isinstance(data, list):
        raise JSONParsingError(
            f"Expected JSON array, received "
            f"{type(data).__name__}."
        )

    return data