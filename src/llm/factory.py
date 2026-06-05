"""
Factory functions for creating LLM providers from configuration.

This module centralizes provider selection and configuration loading.

The rest of the application should never instantiate provider classes
directly. Instead, it should request an implementation through this
factory.

Benefits
--------
- Provider selection is configuration-driven.
- New providers can be added with minimal changes.
- Configuration validation is centralized.
- Error messages are more informative.

Example
-------
>>> agent = get_agent_from_config()
>>> context = agent.parse_experiment_context(...)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from llm.base_agent import LLMAgent
from llm.ollama_agent import OllamaAgent
from llm.anthropic_agent import AnthropicAgent
from llm.openai_agent import OpenAIAgent


# ============================================================================
# Provider registry
# ============================================================================

AGENTS: dict[str, type[LLMAgent]] = {
    "ollama": OllamaAgent,
    "anthropic": AnthropicAgent,
    "openai": OpenAIAgent,
}


# ============================================================================
# Configuration loading
# ============================================================================

def load_config(
    config_path: str | Path = "config.yaml",
) -> dict[str, Any]:
    """
    Load a YAML configuration file.

    Parameters
    ----------
    config_path:
        Path to the YAML configuration file.

    Returns
    -------
    dict[str, Any]
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.

    ValueError
        If the configuration file is empty.
    """
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    if not config:
        raise ValueError(
            f"Configuration file '{path}' is empty."
        )

    return config


# ============================================================================
# Provider creation
# ============================================================================

def get_agent_from_config(
    config_path: str | Path = "config.yaml",
) -> LLMAgent:
    """
    Create an LLM provider from configuration.

    Expected configuration structure:

    llm:
      provider: ollama
      params:
        model: llama3.2
        base_url: http://localhost:11434

    Parameters
    ----------
    config_path:
        Path to the YAML configuration file.

    Returns
    -------
    LLMAgent
        Configured provider instance.

    Raises
    ------
    KeyError
        If required configuration keys are missing.

    ValueError
        If an unsupported provider is specified.
    """
    config = load_config(config_path)

    try:
        llm_config = config["llm"]
    except KeyError as exc:
        raise KeyError(
            "Missing 'llm' section in configuration."
        ) from exc

    try:
        provider_name = llm_config["provider"]
    except KeyError as exc:
        raise KeyError(
            "Missing 'llm.provider' configuration entry."
        ) from exc

    provider_name = provider_name.lower()

    if provider_name not in AGENTS:
        supported = ", ".join(sorted(AGENTS))

        raise ValueError(
            f"Unsupported provider '{provider_name}'. "
            f"Supported providers: {supported}"
        )

    provider_params = llm_config.get("params", {})

    provider_class = AGENTS[provider_name]

    return provider_class(**provider_params)