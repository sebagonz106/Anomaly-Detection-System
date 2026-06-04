"""
Core domain models for the anomaly detection platform.

These models are intentionally generic and schema-driven so the system can
represent many different experimental domains (mass spectrometry, proteomics,
metabolomics, etc.) without requiring code changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RuleType(str, Enum):
    """Supported rule categories."""

    RANGE = "range"
    THRESHOLD = "threshold"
    PPM_ERROR = "ppm_error"
    RATIO = "ratio"
    INTER_FIELD = "inter_field"
    SEQUENCE_MATCH = "sequence_match"
    UNIQUENESS = "uniqueness"

    ZSCORE = "zscore"
    IQR_OUTLIER = "iqr_outlier"
    CORRELATION = "correlation"
    MONOTONIC = "monotonic"
    TEMPORAL_JUMP = "temporal_jump"

    ISOTOPE_PATTERN = "isotope_pattern"
    COVERAGE = "coverage"
    CHARGE_STATE = "charge_state"
    MISSED_CLEAVAGES = "missed_cleavages"


class Severity(str, Enum):
    """Constraint severity level."""

    HARD = "hard"
    SOFT = "soft"


class RuleScope(str, Enum):
    """Evaluation scope for a rule."""

    INDIVIDUAL = "individual"
    GLOBAL = "global"
    GROUP = "group"


@dataclass(slots=True)
class Rule:
    """
    Formal rule representation.

    Attributes
    ----------
    id:
        Unique rule identifier.
    rule_type:
        Rule implementation category.
    fields:
        Dataset fields referenced by the rule.
    params:
        Rule-specific configuration.
    description:
        Human-readable explanation.
    weight:
        Relative importance for anomaly scoring in SA solver.
    severity
    scope
    group_by

    """

    id: str
    rule_type: RuleType
    fields: list[str]
    params: dict[str, Any]
    description: str

    severity: Severity = Severity.HARD
    scope: RuleScope = RuleScope.INDIVIDUAL
    group_by: str | None = None
    weight: float = 1.0


@dataclass(slots=True)
class Measurement:
    """
    Generic experimental measurement.

    The `fields` dictionary stores domain-specific attributes dynamically.
    This design allows the platform to support new experiment types without
    modifying the core model.
    """

    index: int
    fields: dict[str, Any]
    raw_row: dict[str, Any] = field(default_factory=dict)

    def get(self, field_name: str, default: Any = None) -> Any:
        """Return a field value safely."""
        return self.fields.get(field_name, default)

    def has_field(self, field_name: str) -> bool:
        """Check whether a field exists."""
        return field_name in self.fields

    def __repr__(self) -> str:
        preview = dict(list(self.fields.items())[:4])
        return f"Measurement(index={self.index}, fields={preview})"


@dataclass(slots=True)
class ExperimentSchema:
    """
    Schema inferred from a dataset by LLM.

    The schema acts as a contract between the LLM pipeline, rule engine,
    and anomaly solvers.
    """

    fields: dict[str, str]
    key_field: str | None = None
    group_field: str | None = None
    ordered_by: str | None = None


@dataclass(slots=True)
class ExperimentSpec:
    """
    Complete experiment definition.

    Contains the dataset, schema, metadata and all rules required to run
    anomaly detection.
    """

    name: str
    description: str
    technique: str                   # "MS1", "DDA", "proteomics", "metabolomics", ...
    schema: ExperimentSchema
    measurements: list[Measurement]
    rules: list[Rule]
    raw_input: str = ""              # original user description of the problem


@dataclass(slots=True)
class AnomalyResult:
    """
    Solver output.

    Stores anomalies, cleaned data and execution metadata.
    """

    anomalies: list[int]                            # list of measurement indices flagged as anomalous and removed
    clean_dataset: list[Measurement]
    violations_per_rule: dict[str, list[int]]       # {rule_id: [measurement_index, ...], ...}
    explanations: dict[int, str]                    # {index: "<LLM selection explanation>", ...}

    solver_used: str
    iterations: int

    cost_history: list[float] | None = None
    elapsed_seconds: float = 0.0
