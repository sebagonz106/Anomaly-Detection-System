"""
Unit tests for core domain models in the anomaly detection platform.

These tests verify the correct behaviour of the data classes, enumerations,
and helper methods defined in models.py.  The models are the central
contract between different system components (LLM, rule engine, solvers).

Tests cover:
    - RuleType, Severity, RuleScope enums
    - Rule dataclass (with defaults)
    - Measurement and its get/has_field/__repr__ methods
    - ExperimentSchema
    - ExperimentSpec
    - AnomalyResult

Run with: pytest test_models.py -v
"""

import pytest

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))


from domain.models import (
    AnomalyResult,
    ExperimentSchema,
    ExperimentSpec,
    Measurement,
    Rule,
    RuleScope,
    RuleType,
    Severity,
)


# -----------------------------------------------------------------------------
# Tests for enums
# -----------------------------------------------------------------------------

def test_rule_type_enum() -> None:
    """RuleType contains all expected categories."""
    expected = {
        "RANGE", "THRESHOLD", "PPM_ERROR", "RATIO", "INTER_FIELD",
        "SEQUENCE_MATCH", "UNIQUENESS", "ZSCORE", "IQR_OUTLIER",
        "CORRELATION", "MONOTONIC", "TEMPORAL_JUMP", "ISOTOPE_PATTERN",
        "COVERAGE", "CHARGE_STATE", "MISSED_CLEAVAGES"
    }
    assert {member.name for member in RuleType} == expected
    # Check string values (lowercase as defined)
    assert RuleType.RANGE.value == "range"
    assert RuleType.PPM_ERROR.value == "ppm_error"


def test_severity_enum() -> None:
    """Severity has HARD and SOFT."""
    assert Severity.HARD.value == "hard"
    assert Severity.SOFT.value == "soft"
    assert len(Severity) == 2


def test_rule_scope_enum() -> None:
    """RuleScope has INDIVIDUAL, GLOBAL, GROUP."""
    assert RuleScope.INDIVIDUAL.value == "individual"
    assert RuleScope.GLOBAL.value == "global"
    assert RuleScope.GROUP.value == "group"
    assert len(RuleScope) == 3


# -----------------------------------------------------------------------------
# Tests for Rule dataclass
# -----------------------------------------------------------------------------

def test_rule_minimal_construction() -> None:
    """A Rule can be created with only mandatory fields."""
    rule = Rule(
        id="rule_1",
        rule_type=RuleType.RANGE,
        fields=["mz"],
        params={"min": 100, "max": 1000},
        description="m/z must be between 100 and 1000"
    )
    assert rule.id == "rule_1"
    assert rule.rule_type == RuleType.RANGE
    assert rule.fields == ["mz"]
    assert rule.params == {"min": 100, "max": 1000}
    assert rule.description == "m/z must be between 100 and 1000"
    # Defaults
    assert rule.severity == Severity.HARD
    assert rule.scope == RuleScope.INDIVIDUAL
    assert rule.group_by is None
    assert rule.weight == 1.0


def test_rule_with_all_fields() -> None:
    """Rule accepts explicit values for optional fields."""
    rule = Rule(
        id="rule_2",
        rule_type=RuleType.COVERAGE,
        fields=["coverage", "expected_peptides"],
        params={"min_coverage": 0.3},
        description="Coverage must be at least 30%",
        severity=Severity.SOFT,
        scope=RuleScope.GROUP,
        group_by="protein_id",
        weight=2.5
    )
    assert rule.severity == Severity.SOFT
    assert rule.scope == RuleScope.GROUP
    assert rule.group_by == "protein_id"
    assert rule.weight == 2.5


def test_rule_immutability_by_default() -> None:
    """Rule attributes can be mutated (dataclass default is not frozen)."""
    rule = Rule(
        id="r", rule_type=RuleType.THRESHOLD,
        fields=["intensity"], params={"threshold": 1000},
        description="desc"
    )
    rule.weight = 5.0
    assert rule.weight == 5.0


# -----------------------------------------------------------------------------
# Tests for Measurement
# -----------------------------------------------------------------------------

def test_measurement_construction() -> None:
    """Measurement requires index and fields; raw_row is optional."""
    fields = {"mz": 450.1234, "intensity": 15000}
    m = Measurement(index=42, fields=fields)
    assert m.index == 42
    assert m.fields == fields
    assert m.raw_row == {}  # default factory empty dict


def test_measurement_with_raw_row() -> None:
    """raw_row can hold extra metadata."""
    raw = {"anomaly_type": "spike", "scan_id": 1001}
    m = Measurement(index=5, fields={"rt": 12.3}, raw_row=raw)
    assert m.raw_row == raw


def test_measurement_get() -> None:
    """get returns field value or default if missing."""
    m = Measurement(index=0, fields={"a": 1, "b": 2})
    assert m.get("a") == 1
    assert m.get("c") is None
    assert m.get("c", default=999) == 999


def test_measurement_has_field() -> None:
    """has_field returns True only for existing keys."""
    m = Measurement(index=10, fields={"x": "value"})
    assert m.has_field("x") is True
    assert m.has_field("y") is False


def test_measurement_repr() -> None:
    """__repr__ shows index and first 4 fields (safely)."""
    fields = {f"f{i}": i for i in range(10)}  # 10 fields
    m = Measurement(index=7, fields=fields)
    rep = repr(m)
    assert "Measurement(index=7, fields=" in rep
    # Should contain only first 4 keys
    assert "f0" in rep and "f3" in rep
    assert "f4" not in rep  # truncated
    # Ensure no KeyError or other exceptions
    assert isinstance(rep, str)


# -----------------------------------------------------------------------------
# Tests for ExperimentSchema
# -----------------------------------------------------------------------------

def test_experiment_schema_construction() -> None:
    """ExperimentSchema holds field type mapping and optional grouping info."""
    schema = ExperimentSchema(
        fields={"mz": "float", "intensity": "float", "rt": "float"},
        key_field="index",
        group_field="protein_id",
        ordered_by="rt"
    )
    assert schema.fields == {"mz": "float", "intensity": "float", "rt": "float"}
    assert schema.key_field == "index"
    assert schema.group_field == "protein_id"
    assert schema.ordered_by == "rt"


def test_experiment_schema_defaults() -> None:
    """All optional fields default to None."""
    schema = ExperimentSchema(fields={"a": "int"})
    assert schema.key_field is None
    assert schema.group_field is None
    assert schema.ordered_by is None


# -----------------------------------------------------------------------------
# Tests for ExperimentSpec
# -----------------------------------------------------------------------------

def test_experiment_spec_minimal() -> None:
    """ExperimentSpec requires at least name, description, technique, schema, measurements, rules."""
    schema = ExperimentSchema(fields={"val": "float"})
    measurements = [Measurement(index=0, fields={"val": 1.2})]
    rules = [
        Rule(
            id="r1", rule_type=RuleType.RANGE,
            fields=["val"], params={"min": 0, "max": 10},
            description="val in [0,10]"
        )
    ]
    spec = ExperimentSpec(
        name="test_exp",
        description="a test",
        technique="MS1",
        schema=schema,
        measurements=measurements,
        rules=rules
    )
    assert spec.name == "test_exp"
    assert spec.description == "a test"
    assert spec.technique == "MS1"
    assert spec.schema is schema
    assert spec.measurements == measurements
    assert spec.rules == rules
    assert spec.raw_input == ""  # default empty


def test_experiment_spec_with_raw_input() -> None:
    """raw_input can be supplied."""
    raw = "User: find outliers in m/z"
    spec = ExperimentSpec(
        name="exp", description="d", technique="DDA",
        schema=ExperimentSchema(fields={}),
        measurements=[],
        rules=[],
        raw_input=raw
    )
    assert spec.raw_input == raw


# -----------------------------------------------------------------------------
# Tests for AnomalyResult
# -----------------------------------------------------------------------------

def test_anomaly_result_minimal() -> None:
    """AnomalyResult requires anomalies, clean_dataset, violations_per_rule, explanations, solver_used, iterations."""
    clean = [Measurement(index=0, fields={}), Measurement(index=2, fields={})]
    result = AnomalyResult(
        anomalies=[1, 3],
        clean_dataset=clean,
        violations_per_rule={"rule1": [1], "rule2": []},
        explanations={1: "intensity spike", 3: "low SNR"},
        solver_used="greedy",
        iterations=5
    )
    assert result.anomalies == [1, 3]
    assert result.clean_dataset == clean
    assert result.violations_per_rule == {"rule1": [1], "rule2": []}
    assert result.explanations == {1: "intensity spike", 3: "low SNR"}
    assert result.solver_used == "greedy"
    assert result.iterations == 5
    assert result.cost_history is None
    assert result.elapsed_seconds == 0.0


def test_anomaly_result_with_optional_fields() -> None:
    """cost_history and elapsed_seconds can be set."""
    result = AnomalyResult(
        anomalies=[],
        clean_dataset=[],
        violations_per_rule={},
        explanations={},
        solver_used="simulated_annealing",
        iterations=100,
        cost_history=[10.0, 8.5, 7.2],
        elapsed_seconds=1.234
    )
    assert result.cost_history == [10.0, 8.5, 7.2]
    assert result.elapsed_seconds == 1.234


# -----------------------------------------------------------------------------
# Edge cases and type consistency
# -----------------------------------------------------------------------------

def test_measurement_accepts_any_field_types() -> None:
    """Fields dict can hold mixed types as expected in real data."""
    mixed = Measurement(
        index=99,
        fields={
            "int": 42,
            "float": 3.14,
            "str": "peptide",
            "list": [1, 2],
            "none": None
        }
    )
    assert mixed.get("int") == 42
    assert mixed.get("list") == [1, 2]
    assert mixed.get("none") is None


def test_rule_fields_are_typed() -> None:
    """Rule fields list must be a list of strings (enforced by dataclass type)."""
    rule = Rule(
        id="type_test",
        rule_type=RuleType.RATIO,
        fields=["intensity_a", "intensity_b"],
        params={"min_ratio": 0.5, "max_ratio": 2.0},
        description="ratio between 0.5 and 2"
    )
    assert isinstance(rule.fields, list)
    assert all(isinstance(f, str) for f in rule.fields)


def test_anomaly_result_explanations_dictionary() -> None:
    """explanations maps int (index) to str."""
    expl = {0: "outlier", 5: "missing value"}
    result = AnomalyResult(
        anomalies=[0, 5],
        clean_dataset=[],
        violations_per_rule={},
        explanations=expl,
        solver_used="dummy",
        iterations=1
    )
    assert result.explanations[0] == "outlier"
    assert result.explanations[5] == "missing value"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])