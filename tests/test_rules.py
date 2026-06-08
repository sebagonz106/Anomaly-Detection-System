"""
Unit tests for the rule engine and loader.

This test suite verifies:

- loader.py: correct deserialization of JSON rule definitions.
- engine.py: evaluation of all 16 rule types across individual,
  global, and group scopes.

Test fixtures provide reusable measurements and rule objects.

Run with: pytest tests/test_rules.py -v
"""

import json
import math
import tempfile

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

import pytest

from domain.models import Measurement, Rule, RuleType, Severity, RuleScope
from rules.engine import RuleEngine
from rules.loader import load_rules


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def engine() -> RuleEngine:
    """Return a fresh rule engine instance."""
    return RuleEngine()


@pytest.fixture
def sample_measurements() -> list[Measurement]:
    """
    Return a list of 10 synthetic measurements for testing.

    Fields include:
        - mz: mass-to-charge ratio (100-1000)
        - intensity: signal strength (1000-50000)
        - snr: signal-to-noise ratio (5-500)
        - rt: retention time (0-50 min)
        - charge: charge state (1-5)
        - sequence: peptide sequence
        - protein_id: grouping field
        - expected_peptides: expected number of peptides per protein
        - theo_intensity: theoretical isotope intensity
        - obs_intensity: observed isotope intensity
        - isotope_group: cluster ID for isotope pattern
    """
    return [
        Measurement(index=0, fields={
            "mz": 450.12, "intensity": 12000, "snr": 25.5, "rt": 5.2,
            "charge": 2, "sequence": "PEPTIDE", "protein_id": "PROT_A",
            "expected_peptides": 5, "theo_intensity": 1.0, "obs_intensity": 0.95,
            "isotope_group": "cluster1",
        }),
        Measurement(index=1, fields={
            "mz": 451.10, "intensity": 11500, "snr": 24.0, "rt": 10.4,
            "charge": 2, "sequence": "SAMPLEK", "protein_id": "PROT_A",
            "expected_peptides": 5, "theo_intensity": 0.55, "obs_intensity": 0.50,
            "isotope_group": "cluster1",
        }),
        Measurement(index=2, fields={
            "mz": 452.15, "intensity": 1000, "snr": 2.5, "rt": 15.6,
            "charge": 3, "sequence": "ACDEFGHIK", "protein_id": "PROT_A",
            "expected_peptides": 5, "theo_intensity": 0.18, "obs_intensity": 0.18,
            "isotope_group": "cluster2",
        }),
        Measurement(index=3, fields={
            "mz": 1200.0, "intensity": 50000, "snr": 120.0, "rt": 20.8,
            "charge": 4, "sequence": "LNQFAVR", "protein_id": "PROT_B",
            "expected_peptides": 3, "theo_intensity": 0.04, "obs_intensity": 0.20,  # anomaly
            "isotope_group": "cluster2",
        }),
        Measurement(index=4, fields={
            "mz": 99.9, "intensity": -500, "snr": -10.0, "rt": 25.0,
            "charge": 1, "sequence": "MGQIFVK", "protein_id": "PROT_B",
            "expected_peptides": 3, "theo_intensity": 0.006, "obs_intensity": 0.006,
            "isotope_group": "cluster3",
        }),
        Measurement(index=5, fields={
            "mz": 500.0, "intensity": 30000, "snr": 60.0, "rt": 30.2,
            "charge": 5, "sequence": "TITLEVEPSDTIENVK", "protein_id": "PROT_C",
            "expected_peptides": 4, "theo_intensity": 1.0, "obs_intensity": 1.02,
            "isotope_group": "cluster3",
        }),
        Measurement(index=6, fields={
            "mz": 501.0, "intensity": 29000, "snr": 58.0, "rt": 35.4,
            "charge": 5, "sequence": "ALELAGNSK", "protein_id": "PROT_C",
            "expected_peptides": 4, "theo_intensity": 0.55, "obs_intensity": 0.54,
            "isotope_group": "cluster3",
        }),
        Measurement(index=7, fields={
            "mz": 502.0, "intensity": 28000, "snr": 56.0, "rt": 40.6,
            "charge": 5, "sequence": "IINEPTAAAIAYGR", "protein_id": "PROT_C",
            "expected_peptides": 4, "theo_intensity": 0.18, "obs_intensity": 0.19,
            "isotope_group": "cluster3",
        }),
        Measurement(index=8, fields={
            "mz": 503.0, "intensity": 27000, "snr": 54.0, "rt": 45.8,
            "charge": 5, "sequence": "ELISNASDALDK", "protein_id": "PROT_C",
            "expected_peptides": 4, "theo_intensity": 0.04, "obs_intensity": 0.03,
            "isotope_group": "cluster3",
        }),
        Measurement(index=9, fields={
            "mz": 504.0, "intensity": 26000, "snr": 52.0, "rt": 50.0,
            "charge": 5, "sequence": "VVSTAEASSSK", "protein_id": "PROT_C",
            "expected_peptides": 4, "theo_intensity": 0.006, "obs_intensity": 0.007,
            "isotope_group": "cluster3",
        }),
    ]


# =============================================================================
# Tests for loader.py
# =============================================================================

class TestLoader:
    """Test JSON-to-Rule deserialization."""

    def test_load_rules_minimal(self) -> None:
        """Load a minimal rule with only required fields."""
        json_rules = [
            {
                "id": "R1",
                "rule_type": "range",
                "fields": ["mz"],
                "params": {"min": 100, "max": 1000},
                "description": "m/z range",
            }
        ]
        rules = load_rules(json_rules)
        assert len(rules) == 1
        rule = rules[0]
        assert rule.id == "R1"
        assert rule.rule_type == RuleType.RANGE
        assert rule.fields == ["mz"]
        assert rule.params == {"min": 100, "max": 1000}
        assert rule.description == "m/z range"
        assert rule.severity == Severity.HARD      # default
        assert rule.scope == RuleScope.INDIVIDUAL  # default
        assert rule.group_by is None
        assert rule.weight == 1.0

    def test_load_rules_full(self) -> None:
        """Load a rule with all optional fields."""
        json_rules = [
            {
                "id": "R2",
                "rule_type": "ppm_error",
                "fields": ["observed_mz", "theoretical_mz"],
                "params": {"tolerance_ppm": 10},
                "description": "mass accuracy",
                "severity": "soft",
                "scope": "global",
                "group_by": "run_id",
                "weight": 2.5,
            }
        ]
        rules = load_rules(json_rules)
        rule = rules[0]
        assert rule.severity == Severity.SOFT
        assert rule.scope == RuleScope.GLOBAL
        assert rule.group_by == "run_id"
        assert rule.weight == 2.5

    def test_load_rules_invalid_type_raises(self) -> None:
        """Invalid rule_type string raises ValueError."""
        json_rules = [
            {
                "id": "R3",
                "rule_type": "nonexistent",
                "fields": [],
                "params": {},
                "description": "",
            }
        ]
        with pytest.raises(ValueError):
            load_rules(json_rules)


# =============================================================================
# Tests for engine.py - Individual Rules
# =============================================================================

class TestIndividualRules:
    """Test rule types that operate per measurement."""

    def test_range_rule(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Range rule: m/z between 100 and 1000."""
        rule = Rule(
            id="R_range",
            rule_type=RuleType.RANGE,
            fields=["mz"],
            params={"min": 100.0, "max": 1000.0},
            description="",
        )
        violations = engine.evaluate(rule, sample_measurements)
        # Indices with mz outside [100,1000]: index 3 (1200) and index 4 (99.9)
        assert violations == [3, 4]

    def test_threshold_rule(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Threshold: snr > 10."""
        rule = Rule(
            id="R_thr",
            rule_type=RuleType.THRESHOLD,
            fields=["snr"],
            params={"operator": ">", "value": 10.0},
            description="",
        )
        violations = engine.evaluate(rule, sample_measurements)
        # snr <= 10: index 2 (2.5) and index 4 (-10.0) - negative also violates
        assert set(violations) == {2, 4}

    def test_ppm_error_rule(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """ppm error: |obs - theo| / theo * 1e6 <= 10."""
        # Create a small custom dataset with theoretical and observed m/z
        custom_meas = [
            Measurement(index=0, fields={"theo": 500.0, "obs": 500.005}),   # 10 ppm
            Measurement(index=1, fields={"theo": 500.0, "obs": 500.010}),   # 20 ppm
            Measurement(index=2, fields={"theo": 0.0, "obs": 1.0}),         # division by zero
        ]
        rule = Rule(
            id="R_ppm",
            rule_type=RuleType.PPM_ERROR,
            fields=["obs", "theo"],
            params={"tolerance_ppm": 10, "theoretical_field": "theo", "observed_field": "obs"},
            description="",
        )
        violations = engine.evaluate(rule, custom_meas)
        # index 1 violates (20 > 10), index 2 violates because theo=0
        assert violations == [1, 2]

    def test_ratio_rule(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Ratio: intensity_A / intensity_B between 0.5 and 2.0."""
        custom_meas = [
            Measurement(index=0, fields={"A": 100, "B": 50}),   # ratio 2.0 (ok)
            Measurement(index=1, fields={"A": 100, "B": 20}),   # ratio 5.0 (violates)
            Measurement(index=2, fields={"A": 100, "B": 0}),    # division by zero -> violate
        ]
        rule = Rule(
            id="R_ratio",
            rule_type=RuleType.RATIO,
            fields=[],
            params={"numerator": "A", "denominator": "B", "min": 0.5, "max": 2.0},
            description="",
        )
        violations = engine.evaluate(rule, custom_meas)
        assert violations == [1, 2]

    def test_inter_field_expression(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Inter-field: intensity / noise > 3.0."""
        custom_meas = [
            Measurement(index=0, fields={"intensity": 100, "noise": 10}),   # 10 > 3 OK
            Measurement(index=1, fields={"intensity": 20, "noise": 10}),    # 2 > 3 violate
        ]
        rule = Rule(
            id="R_inter",
            rule_type=RuleType.INTER_FIELD,
            fields=[],
            params={
                "expression": "intensity / noise",
                "expected": ">",
                "value": 3.0,
            },
            description="",
        )
        violations = engine.evaluate(rule, custom_meas)
        assert violations == [1]

    def test_sequence_match(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Sequence must match regex pattern for tryptic peptide (ends with K/R)."""
        rule = Rule(
            id="R_seq",
            rule_type=RuleType.SEQUENCE_MATCH,
            fields=["sequence"],
            params={"pattern": r"[KR]$", "match": True},
            description="",
        )
        violations = engine.evaluate(rule, sample_measurements)
        # Indices where sequence does NOT end with K or R:
        # index 2 "ACDEFGHIK" ends with K -> OK
        # index 3 "LNQFAVR" ends with R -> OK
        # index 4 "MGQIFVK" ends with K -> OK
        # index 5 "...VK" ends with K -> OK
        # index 6 "ALELAGNSK" ends with K -> OK
        # index 7 "IINEPTAAAIAYGR" ends with R -> OK
        # index 8 "ELISNASDALDK" ends with K -> OK
        # index 9 "VVSTAEASSSK" ends with K -> OK
        # index 0 "PEPTIDE" ends with E -> violate
        # index 1 "SAMPLEK" ends with K -> OK
        assert violations == [0]

    def test_uniqueness(self, engine: RuleEngine) -> None:
        """Uniqueness: duplicate peptide sequences."""
        meas = [
            Measurement(0, {"peptide": "A"}),
            Measurement(1, {"peptide": "B"}),
            Measurement(2, {"peptide": "A"}),  # duplicate
            Measurement(3, {"peptide": "C"}),
            Measurement(4, {"peptide": "B"}),  # duplicate
        ]
        rule = Rule(
            id="R_unique",
            rule_type=RuleType.UNIQUENESS,
            fields=["peptide"],
            params={},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        # All indices that are part of duplicate groups: 0,1,2,4 (index 3 is unique)
        assert sorted(violations) == [0, 1, 2, 4]


# =============================================================================
# Tests for engine.py - Global Rules
# =============================================================================

class TestGlobalRules:
    """Test rule types that consider the entire dataset."""

    def test_zscore(self, engine: RuleEngine) -> None:
        """Z-score > 2.0 flags outliers."""
        meas = [
            Measurement(i, {"value": v}) for i, v in enumerate([10, 12, 11, 13, 12, 100])
        ]
        rule = Rule(
            id="R_z",
            rule_type=RuleType.ZSCORE,
            fields=["value"],
            params={"threshold": 2.0},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        # Only the extreme value 100 should be flagged
        assert violations == [5]

    def test_iqr_outlier(self, engine: RuleEngine) -> None:
        """IQR with k=1.5 flags points beyond 1.5*IQR."""
        # Data: 1,2,3,4,5,6,7,8,9,100
        meas = [Measurement(i, {"val": v}) for i, v in enumerate([1,2,3,4,5,6,7,8,9,100])]
        rule = Rule(
            id="R_iqr",
            rule_type=RuleType.IQR_OUTLIER,
            fields=["val"],
            params={"k": 1.5},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        # 100 is the only outlier (index 9)
        assert violations == [9]

    def test_correlation_global_ok(self, engine: RuleEngine) -> None:
        """Correlation >= min_r returns empty list."""
        # Perfectly correlated
        meas = [
            Measurement(i, {"a": i, "b": 2*i}) for i in range(10)
        ]
        rule = Rule(
            id="R_corr",
            rule_type=RuleType.CORRELATION,
            fields=[],
            params={"field_a": "a", "field_b": "b", "min_r": 0.99},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        assert violations == []

    def test_correlation_global_fails_returns_outliers(self, engine: RuleEngine) -> None:
        """When global correlation fails, return points with largest residuals."""
        # Mostly linear but one outlier (index 5)
        meas = [
            Measurement(i, {"a": i, "b": i}) for i in range(10)
        ]
        meas[5].fields["b"] = 100  # outlier
        rule = Rule(
            id="R_corr",
            rule_type=RuleType.CORRELATION,
            fields=[],
            params={"field_a": "a", "field_b": "b", "min_r": 0.99},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        # Should flag the outlier at index 5
        assert violations == [5]

    def test_monotonic_increasing(self, engine: RuleEngine) -> None:
        # Sequence: 1, 3, 2, 4, 5
        meas = [Measurement(i, {"rt": v}) for i, v in enumerate([1.0, 3.0, 2.0, 4.0, 5.0])]
        rule = Rule(
            id="R_mono",
            rule_type=RuleType.MONOTONIC,
            fields=["rt"],
            params={"order": "increasing"},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        # Both possible minimal removals (index 1 or index 2) are acceptable
        assert violations == [1] or violations == [2]
        # Additionally, check that after removal the sequence is increasing
        remaining = [m for i, m in enumerate(meas) if i not in violations]
        vals = [m.fields["rt"] for m in remaining]
        assert all(vals[i] <= vals[i+1] for i in range(len(vals)-1))
        # And that the removal count is minimal (should be 1)
        assert len(violations) == 1

    def test_monotonic_decreasing(self, engine: RuleEngine) -> None:
        """Decreasing sequence test."""
        meas = [Measurement(i, {"val": v}) for i, v in enumerate([5,4,6,3,2])]
        rule = Rule(
            id="R_mono_dec",
            rule_type=RuleType.MONOTONIC,
            fields=["val"],
            params={"order": "decreasing"},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        # LDS (negated) would keep [5,4,3,2] -> remove index 2 (value 6)
        assert violations == [2]

    def test_temporal_jump_absolute(self, engine: RuleEngine) -> None:
        """Detect absolute jumps > 10."""
        meas = [Measurement(i, {"value": v}) for i, v in enumerate([10, 12, 15, 30, 32])]
        rule = Rule(
            id="R_jump",
            rule_type=RuleType.TEMPORAL_JUMP,
            fields=["value"],
            params={"max_abs_jump": 10.0},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        # Jump from 15 to 30 is +15 > 10 -> index 3 is flagged
        assert violations == [3]

    def test_temporal_jump_relative(self, engine: RuleEngine) -> None:
        """Detect relative jumps > 0.5 (50%)."""
        meas = [Measurement(i, {"value": v}) for i, v in enumerate([100, 60, 55])]
        rule = Rule(
            id="R_jump_rel",
            rule_type=RuleType.TEMPORAL_JUMP,
            fields=["value"],
            params={"max_rel_jump": 0.5},
            description="",
        )
        violations = engine.evaluate(rule, meas)
        # 100 -> 60 is -40% (rel 0.4 < 0.5, OK)
        # 60 -> 55 is -8.3% (OK)
        # No violation
        assert violations == []


# =============================================================================
# Tests for engine.py - Group Rules
# =============================================================================

class TestGroupRules:
    """Test rule types that evaluate per group."""

    def test_isotope_pattern_ok(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Isotope pattern with cosine similarity."""
        # Use cluster3 (indices 5-9) which has good pattern
        rule = Rule(
            id="R_iso",
            rule_type=RuleType.ISOTOPE_PATTERN,
            fields=["obs_intensity"],
            params={
                "theoretical_field": "theo_intensity",
                "tolerance": 0.1,
                "metric": "cosine",
            },
            description="",
            group_by="isotope_group",
        )
        violations = engine.evaluate(rule, sample_measurements)
        # cluster1 (0,1) should be OK (sim ~1)
        # cluster2 (2,3) includes index 3 with anomaly (obs=0.20 vs theo=0.04) -> similarity low -> whole cluster flagged
        # cluster3 (5-9) should be OK
        assert violations == [2, 3]  # both indices of cluster2 are flagged

    def test_coverage_fails(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Coverage rule: at least 80% of expected peptides present."""
        # Group by protein_id
        # PROT_A expected 5, has 3 measurements (indices 0,1,2) -> coverage 3/5=0.6 < 0.8 -> flag weakest (intensity order)
        # PROT_B expected 3, has 2 measurements (indices 3,4) -> coverage 0.667 < 0.8 -> flag weakest (intensity 3=50000,4=-500 -> 4)
        # PROT_C expected 4, has 5 measurements (indices 5-9) -> coverage 1.25 > 0.8 -> OK
        rule = Rule(
            id="R_cov",
            rule_type=RuleType.COVERAGE,
            fields=["intensity"],
            params={
                "expected_values_field": "expected_peptides",
                "min_fraction": 0.8,
            },
            description="",
            group_by="protein_id",
        )
        violations = engine.evaluate(rule, sample_measurements)
        # Expected: for PROT_A the weakest intensity among its 3 is index 2 (intensity=1000)
        # For PROT_B the weakest is index 4 (intensity=-500)
        assert set(violations) == {2, 4}

    def test_charge_state_valid(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Charge state plausibility based on mass (heuristic)."""
        # Use custom data: mass=800 Da, charge 2 (OK), charge 7 (invalid)
        custom = [
            Measurement(0, {"charge": 2, "mass": 800}),
            Measurement(1, {"charge": 7, "mass": 800}),
        ]
        rule = Rule(
            id="R_charge",
            rule_type=RuleType.CHARGE_STATE,
            fields=["charge"],
            params={"mass_field": "mass", "min_z": 1, "max_z": 6},
            description="",
        )
        violations = engine.evaluate(rule, custom)
        assert violations == [1]

    def test_missed_cleavages(self, engine: RuleEngine) -> None:
        """Missed cleavages in tryptic peptides."""
        custom = [
            Measurement(0, {"sequence": "PEPTIDE"}),          # no K/R -> 0 missed
            Measurement(1, {"sequence": "K"}),                # C-terminal only -> 0 missed
            Measurement(2, {"sequence": "KR"}),               # one internal cleavage site? pattern finds 'K' at position 0, C-terminal not counted -> 1 missed
            Measurement(3, {"sequence": "KRP"}),              # K not followed by P -> 1 missed (K)
            Measurement(4, {"sequence": "KPR"}),              # K followed by P -> not cleaved, but R at end -> 0 missed
        ]
        rule = Rule(
            id="R_missed",
            rule_type=RuleType.MISSED_CLEAVAGES,
            fields=["sequence"],
            params={"enzyme": "trypsin", "max_missed": 0},
            description="",
        )
        violations = engine.evaluate(rule, custom)
        # Index 2 and 3 have missed cleavages > 0
        assert violations == [2, 3]


# =============================================================================
# Tests for engine.py - Public API methods
# =============================================================================

class TestEnginePublicAPI:
    """Test all_violations, is_feasible, and cost."""

    def test_all_violations(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """all_violations returns dict mapping rule_id to violations."""
        rules = [
            Rule(id="R1", rule_type=RuleType.RANGE, fields=["mz"],
                 params={"min": 100, "max": 1000}, description=""),
            Rule(id="R2", rule_type=RuleType.THRESHOLD, fields=["snr"],
                 params={"operator": ">", "value": 10}, description=""),
        ]
        result = engine.all_violations(rules, sample_measurements)
        assert set(result.keys()) == {"R1", "R2"}
        assert result["R1"] == [3, 4]
        assert result["R2"] == [2, 4]

    def test_is_feasible_true(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """All hard rules satisfied -> True."""
        rules = [
            Rule(id="R1", rule_type=RuleType.RANGE, fields=["mz"],
                 params={"min": 0, "max": 2000}, description="", severity=Severity.HARD),
        ]
        assert engine.is_feasible(rules, sample_measurements) is True

    def test_is_feasible_false(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """At least one hard rule violated -> False."""
        rules = [
            Rule(id="R1", rule_type=RuleType.RANGE, fields=["mz"],
                 params={"min": 200, "max": 500}, description="", severity=Severity.HARD),
        ]
        assert engine.is_feasible(rules, sample_measurements) is False

    def test_cost_function(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        """Cost sums weighted violations with alpha/beta multipliers."""
        rules = [
            Rule(id="R1", rule_type=RuleType.RANGE, fields=["mz"],
                 params={"min": 100, "max": 1000}, description="", severity=Severity.HARD, weight=2.0),
            Rule(id="R2", rule_type=RuleType.THRESHOLD, fields=["snr"],
                 params={"operator": ">", "value": 10}, description="", severity=Severity.SOFT, weight=1.5),
        ]
        # R1 violations: indices [3,4] -> 2 violations
        # R2 violations: indices [2,4] -> 2 violations
        # cost = (2 * 2.0 * 100) + (2 * 1.5 * 10) = 400 + 30 = 430
        cost = engine.cost(rules, sample_measurements, alpha=100, beta=10)
        assert cost == pytest.approx(430.0)


# =============================================================================
# Edge cases and error handling
# =============================================================================

class TestEdgeCases:
    """Test engine behaviour with empty data, missing fields, etc."""

    def test_empty_measurements(self, engine: RuleEngine) -> None:
        rule = Rule(id="R", rule_type=RuleType.RANGE, fields=["mz"],
                    params={"min": 0, "max": 100}, description="")
        assert engine.evaluate(rule, []) == []

    def test_missing_field_in_measurement(self, engine: RuleEngine) -> None:
        """If a required field is missing, the measurement is considered violating."""
        meas = [
            Measurement(0, {"mz": 50}),
            Measurement(1, {"other": 100}),  # missing 'mz'
        ]
        rule = Rule(id="R", rule_type=RuleType.RANGE, fields=["mz"],
                    params={"min": 0, "max": 100}, description="")
        violations = engine.evaluate(rule, meas)
        # Index 1 is missing -> violation
        assert violations == [1]

    def test_numeric_conversion_failure(self, engine: RuleEngine) -> None:
        """Non-numeric values that cannot be cast to float are violations."""
        meas = [
            Measurement(0, {"value": "not a number"}),
            Measurement(1, {"value": 42}),
        ]
        rule = Rule(id="R", rule_type=RuleType.THRESHOLD, fields=["value"],
                    params={"operator": ">", "value": 10}, description="")
        violations = engine.evaluate(rule, meas)
        assert violations == [0]

    def test_group_by_none_for_group_rule(self, engine: RuleEngine) -> None:
        """If group rule has no group_by, treat entire dataset as one group."""
        meas = [
            Measurement(0, {"theo": 1.0, "obs": 0.9}),
            Measurement(1, {"theo": 0.5, "obs": 0.4}),
        ]
        rule = Rule(
            id="R_iso",
            rule_type=RuleType.ISOTOPE_PATTERN,
            fields=["obs"],
            params={"theoretical_field": "theo", "tolerance": 0.2},
            description="",
            group_by=None,
        )
        violations = engine.evaluate(rule, meas)
        # Similarity high, should be no violation
        assert violations == []


# =============================================================================
# Integration test: loader + engine together
# =============================================================================

class TestIntegration:
    """Test that rules loaded from JSON work correctly in the engine."""

    def test_loader_and_engine(self, engine: RuleEngine, sample_measurements: list[Measurement]) -> None:
        json_rules = [
            {
                "id": "R1",
                "rule_type": "range",
                "fields": ["mz"],
                "params": {"min": 100, "max": 1000},
                "description": "m/z range",
                "severity": "hard",
            },
            {
                "id": "R2",
                "rule_type": "zscore",
                "fields": ["intensity"],
                "params": {"threshold": 1.5},
                "description": "z-score outlier",
                "severity": "soft",
            },
        ]
        rules = load_rules(json_rules)
        violations = engine.all_violations(rules, sample_measurements)
        assert violations["R1"] == [3, 4]
        # zscore on intensity: high intensity at index 3 (50000) likely outlier
        assert set(violations["R2"]) == {3}


# =============================================================================
# Run tests if executed directly
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])