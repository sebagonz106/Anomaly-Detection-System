"""
Comprehensive test suite for the LLM module.

This file tests:

- utils.py: JSON extraction, normalization, exception handling.
- prompts.py: Correct construction and content of prompts.
- base_agent.py: Abstract base class behaviour (via concrete OllamaAgent).
- ollama_agent.py: Communication, retries, and JSON parsing.
- factory.py: Configuration loading and provider instantiation.

Integration tests with a real Ollama instance are marked with
``@pytest.mark.integration``. They will be skipped if Ollama is not
reachable or if the required model is not available.

To run only unit tests (no external calls):
    pytest test_llm.py -m "not integration"

To run all tests including real Ollama calls:
    pytest test_llm.py

Make sure Ollama is running locally and the model "llama3.2" (or the one
configured) is pulled before running integration tests.
"""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from llm.base_agent import LLMAgent
from llm.factory import AGENTS, get_agent_from_config, load_config
from llm.ollama_agent import OllamaAgent
from llm.prompts import (
    build_context_extraction_prompt,
    build_explanation_prompt,
    build_rule_extraction_prompt,
)
from llm.utils import (
    JSONParsingError,
    LLMResponseError,
    ProviderConnectionError,
    extract_json,
    extract_json_array,
    extract_json_object,
    normalize_response,
    safe_json_loads,
)

from domain.models import ExperimentSchema, Measurement, Rule, RuleType, Severity, RuleScope


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_config_yaml() -> str:
    """Return a minimal valid configuration YAML string."""
    return """
llm:
  provider: ollama
  params:
    model: llama3.2
    base_url: http://localhost:11434
    temperature: 0.2
"""


@pytest.fixture
def sample_config_file(sample_config_yaml: str) -> Path:
    """Create a temporary configuration file and return its path."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as f:
        f.write(sample_config_yaml)
        return Path(f.name)


@pytest.fixture
def sample_measurement() -> Measurement:
    """Return a simple measurement for testing explanations."""
    return Measurement(
        index=0,
        fields={"mz": 450.1234, "intensity": 12000.0, "rt": 12.5},
        raw_row={"scan": 101},
    )


@pytest.fixture
def sample_rules() -> list[Rule]:
    """Return a list of sample rules."""
    return [
        Rule(
            id="R1",
            rule_type=RuleType.RANGE,
            fields=["mz"],
            params={"min": 100.0, "max": 1000.0},
            description="m/z must be between 100 and 1000 Da",
        ),
        Rule(
            id="R2",
            rule_type=RuleType.THRESHOLD,
            fields=["intensity"],
            params={"operator": ">", "value": 1000.0},
            description="Intensity must be above 1000 counts",
        ),
    ]


# =============================================================================
# Tests for utils.py
# =============================================================================

class TestUtils:
    """Test all functions in llm.utils."""

    def test_normalize_response_extracts_json_object(self) -> None:
        """normalize_response should extract a JSON object from surrounding text."""
        text = 'Here is the result: {"name": "test", "value": 42} and some trailing text.'
        extracted = normalize_response(text)
        assert extracted == '{"name": "test", "value": 42}'

    def test_normalize_response_extracts_json_array(self) -> None:
        """normalize_response should extract a JSON array."""
        text = "```json\n[1, 2, 3]\n```"
        extracted = normalize_response(text)
        assert extracted == "[1, 2, 3]"

    def test_normalize_response_raises_on_no_json(self) -> None:
        """normalize_response raises JSONParsingError if no JSON found."""
        with pytest.raises(JSONParsingError, match="No JSON object or array found"):
            normalize_response("This is plain text without any brackets.")

    def test_safe_json_loads_valid(self) -> None:
        """safe_json_loads parses valid JSON."""
        data = safe_json_loads('{"key": "value"}')
        assert data == {"key": "value"}

    def test_safe_json_loads_invalid(self) -> None:
        """safe_json_loads raises JSONParsingError on invalid JSON."""
        with pytest.raises(JSONParsingError, match="Invalid JSON response"):
            safe_json_loads("{not valid}")

    def test_extract_json_from_markdown(self) -> None:
        """extract_json handles markdown code fences."""
        text = "```json\n{\"a\": 1}\n```"
        result = extract_json(text)
        assert result == {"a": 1}

    def test_extract_json_object_success(self) -> None:
        """extract_json_object returns dict when JSON is an object."""
        text = '{"key": "value"}'
        result = extract_json_object(text)
        assert result == {"key": "value"}

    def test_extract_json_object_fails_on_array(self) -> None:
        """extract_json_object raises if response is an array."""
        with pytest.raises(JSONParsingError, match="Expected JSON object, received list"):
            extract_json_object("[1,2,3]")

    def test_extract_json_array_success(self) -> None:
        """extract_json_array returns list when JSON is an array."""
        text = "[1, 2, 3]"
        result = extract_json_array(text)
        assert result == [1, 2, 3]

    def test_extract_json_array_fails_on_object(self) -> None:
        """extract_json_array raises if response is an object."""
        with pytest.raises(JSONParsingError, match="Expected JSON array, received dict"):
            extract_json_array('{"a":1}')


# =============================================================================
# Tests for prompts.py
# =============================================================================

class TestPrompts:
    """Test that prompt builders return non-empty strings with expected content."""

    def test_build_context_extraction_prompt(self) -> None:
        prompt = build_context_extraction_prompt()
        assert isinstance(prompt, str)
        assert len(prompt) > 100
        assert "MUST return ONLY valid JSON" in prompt
        assert "experiment name" in prompt.lower()

    def test_build_rule_extraction_prompt(self) -> None:
        fields = {"mz": "float", "intensity": "float"}
        technique = "MS1"
        prompt = build_rule_extraction_prompt(technique, fields)
        assert "MS1" in prompt
        assert "mz" in prompt
        assert "intensity" in prompt
        assert "AVAILABLE DATASET FIELDS" in prompt


    def test_build_explanation_prompt(self) -> None:
        technique = "proteomics"
        measurement_json = '{"peptide": "PEPTIDE"}'
        rules_json = '[{"id": "R1", "description": "rule"}]'
        prompt = build_explanation_prompt(technique, measurement_json, rules_json)
        assert "proteomics" in prompt
        assert "PEPTIDE" in prompt
        assert "R1" in prompt


# =============================================================================
# Tests for factory.py
# =============================================================================


class TestFactory:
    """Test configuration loading and provider instantiation."""

    def test_load_config_ok(self, sample_config_file: Path) -> None:
        config = load_config(sample_config_file)
        assert "llm" in config
        assert config["llm"]["provider"] == "ollama"
        assert config["llm"]["params"]["model"] == "llama3.2"

    def test_load_config_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_config("/non/existent/file.yaml")

    def test_load_config_empty_file(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.yaml"
        empty.touch()
        with pytest.raises(ValueError, match="is empty"):
            load_config(empty)

    @pytest.mark.skipif(
        not AGENTS,
        reason="No LLM providers registered (missing dependencies)."
    )
    def test_get_agent_from_config_ollama(self, sample_config_file: Path) -> None:
        agent = get_agent_from_config(sample_config_file)
        assert isinstance(agent, OllamaAgent)
        assert agent.model == "llama3.2"
        assert agent.base_url == "http://localhost:11434"
        assert agent.temperature == 0.2

    def test_get_agent_from_config_missing_llm_section(self, tmp_path: Path) -> None:
        config_path = tmp_path / "bad.yaml"
        config_path.write_text("other: value", encoding="utf-8")
        with pytest.raises(KeyError, match="Missing 'llm' section"):
            get_agent_from_config(config_path)

    def test_get_agent_from_config_unsupported_provider(self, tmp_path: Path) -> None:
        config_path = tmp_path / "bad.yaml"
        config_path.write_text("llm:\n  provider: unsupported", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported provider 'unsupported'"):
            get_agent_from_config(config_path)

    @pytest.mark.skipif(
        not AGENTS,
        reason="No LLM providers registered (missing dependencies)."
    )
    def test_agent_registry_contains_expected(self) -> None:
        assert "ollama" in AGENTS
        assert AGENTS["ollama"] is OllamaAgent


# =============================================================================
# Tests for OllamaAgent (Unit tests with mocks)
# =============================================================================

class TestOllamaAgentUnit:
    """Unit tests for OllamaAgent that mock HTTP requests."""

    @pytest.fixture
    def mock_agent(self) -> OllamaAgent:
        return OllamaAgent(model="test-model", base_url="http://fake")

    def test_chat_success(self, mock_agent: OllamaAgent) -> None:
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "message": {"content": "Hello from model"}
            }
            mock_post.return_value = mock_response

            response = mock_agent._chat("system", "user")
            assert response == "Hello from model"
            mock_post.assert_called_once()

    def test_chat_http_error(self, mock_agent: OllamaAgent) -> None:
        with patch("requests.post") as mock_post:
            mock_post.side_effect = requests.ConnectionError("Refused")
            with pytest.raises(ProviderConnectionError, match="Failed to communicate"):
                mock_agent._chat("system", "user")

    def test_chat_invalid_response_format(self, mock_agent: OllamaAgent) -> None:
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {}  # missing "message"
            mock_post.return_value = mock_response
            with pytest.raises(ProviderConnectionError, match="Unexpected Ollama response"):
                mock_agent._chat("system", "user")

    def test_chat_with_retry_success_after_failure(self, mock_agent: OllamaAgent) -> None:
        """Test that retry recovers from transient failures."""
        with patch.object(mock_agent, "_chat") as mock_chat:
            # First attempt fails, second succeeds
            mock_chat.side_effect = [
                ProviderConnectionError("temp"),
                "Success response",
            ]
            response = mock_agent._chat_with_retry("sys", "usr")
            assert response == "Success response"
            assert mock_chat.call_count == 2

    def test_chat_with_retry_all_fail(self, mock_agent: OllamaAgent) -> None:
        with patch.object(mock_agent, "_chat") as mock_chat:
            mock_chat.side_effect = ProviderConnectionError("always fails")
            with pytest.raises(ProviderConnectionError, match="after 3 attempts"):
                mock_agent._chat_with_retry("sys", "usr")
            assert mock_chat.call_count == 3

    def test_validate_response_empty(self, mock_agent: OllamaAgent) -> None:
        with pytest.raises(LLMResponseError, match="empty response"):
            mock_agent._validate_response("   ")

    def test_validate_response_none(self, mock_agent: OllamaAgent) -> None:
        with pytest.raises(LLMResponseError, match="null response"):
            mock_agent._validate_response(None)


# =============================================================================
# Integration tests with real Ollama instance
# =============================================================================

def is_ollama_available(model: str = "llama3.2", base_url: str = "http://localhost:11434") -> bool:
    """
    Check if Ollama is running and the required model is available.
    """
    try:
        # Check if server is reachable
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        if resp.status_code != 200:
            return False
        data = resp.json()
        models = [m["name"] for m in data.get("models", [])]
        # The model name may appear with or without :latest suffix
        return any(model in m for m in models)
    except Exception:
        return False


@pytest.mark.integration
@pytest.mark.skipif(
    not is_ollama_available(),
    reason="Ollama not available or model 'llama3.2' not pulled"
)
class TestOllamaAgentIntegration:
    """
    Integration tests that send real requests to a local Ollama instance.
    These tests verify that the agent can parse real LLM responses
    into the expected JSON structures.
    """

    @pytest.fixture
    def ollama_agent(self) -> OllamaAgent:
        return OllamaAgent(
            model="llama3.2",
            base_url="http://localhost:11434",
            temperature=0.1,
            max_retries=2,
        )

    def test_parse_experiment_context_real(self, ollama_agent: OllamaAgent) -> None:
        """Test context extraction with a realistic MS1 experiment description."""
        user_desc = (
            "We performed LC-MS/MS analysis of tryptic peptides from human plasma. "
            "The data contains m/z values, intensities, and retention times."
        )
        column_names = ["mz", "intensity", "rt", "charge"]
        sample_rows = [
            {"mz": 450.12, "intensity": 12000, "rt": 12.5, "charge": 2},
            {"mz": 678.34, "intensity": 8900, "rt": 15.1, "charge": 3},
        ]
        result = ollama_agent.parse_experiment_context(
            user_description=user_desc,
            column_names=column_names,
            sample_rows=sample_rows,
        )

        print("Parsed context:", result)

        # The result should be a dict with expected keys
        assert isinstance(result, dict)
        assert "name" in result
        assert "technique" in result
        assert "schema" in result
        assert "fields" in result["schema"]
        # The technique should be something like "MS1" or "proteomics"
        assert result["technique"] in {"MS1", "MS2", "proteomics", "DDA", "other"}

    def test_parse_rules_real(self, ollama_agent: OllamaAgent) -> None:
        """Test rule formalization with a real LLM."""
        user_rules = (
            "1. m/z values must be between 100 and 2000 Da.\n"
            "2. Signal-to-noise ratio should be greater than 10.\n"
            "3. Retention time should increase monotonically."
        )
        schema = ExperimentSchema(
            fields={"mz": "float", "snr": "float", "rt": "float"}
        )
        technique = "MS1"
        rules = ollama_agent.parse_rules(user_rules, schema, technique)

        print("Parsed rules:", rules)

        assert isinstance(rules, list)
        assert len(rules) >= 1
        # Check structure of the first rule
        first = rules[0]
        assert "id" in first
        assert "rule_type" in first
        assert "fields" in first
        assert "params" in first
        assert "description" in first

    def test_explain_anomaly_real(
        self,
        ollama_agent: OllamaAgent,
        sample_measurement: Measurement,
        sample_rules: list[Rule],
    ) -> None:
        """Test anomaly explanation generation."""
        technique = "MS1"
        explanation = ollama_agent.explain_anomaly(
            measurement=sample_measurement,
            violated_rules=sample_rules,
            technique=technique,
        )

        print("Anomaly explanation:", explanation)

        assert isinstance(explanation, str)
        assert len(explanation) > 20
        # Should contain some relevant keywords
        lower_exp = explanation.lower()
        assert any(keyword in lower_exp for keyword in ["m/z", "intensity", "range", "threshold"])


# =============================================================================
# Tests for base_agent abstract methods (via concrete implementation)
# =============================================================================

def test_base_agent_abstract_methods_implemented() -> None:
    """Ensure the concrete OllamaAgent implements all abstract methods."""
    # The class will raise TypeError if any abstract method is missing.
    agent = OllamaAgent()
    # Check that the required methods exist (they are defined in base_agent)
    assert hasattr(agent, "_chat")
    assert hasattr(agent, "explain_anomaly")
    # parse_experiment_context and parse_rules are implemented in base_agent
    # and call _chat_with_retry, which is also defined.
    assert callable(agent.parse_experiment_context)
    assert callable(agent.parse_rules)


# =============================================================================
# End of test file
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])