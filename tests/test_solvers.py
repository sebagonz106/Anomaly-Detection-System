"""
Comprehensive test suite for anomaly detection solvers.

This file tests:

- base_solver.py: mandatory removals pre‑computation.
- csp_solver.py: exact minimal anomaly detection.
- sa_solver.py: heuristic near‑optimal detection.
- factory.py: solver creation from configuration.

The tests use small (n < 20) and medium (n ≈ 100) synthetic datasets
to verify correctness, optimality (for CSP), and feasibility (for SA).

Run with: pytest tests/test_solvers.py -v
"""

import tempfile
from typing import List

import pytest
import yaml

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from domain.models import (
    ExperimentSchema,
    ExperimentSpec,
    Measurement,
    Rule,
    RuleType,
    Severity,
    RuleScope,
)
from rules.engine import RuleEngine
from solvers.base_solver import AnomalySolver
from solvers.csp_solver import CSPSolver
from solvers.sa_solver import SimulatedAnnealingSolver
from solvers.factory import get_solver, load_solver_config


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def small_measurements() -> List[Measurement]:
    """Create 10 measurements with m/z values and a unique index."""
    return [
        Measurement(index=i, fields={"mz": 100.0 + i * 10.0, "intensity": 1000.0 * (i + 1)})
        for i in range(10)
    ]


@pytest.fixture
def medium_measurements() -> List[Measurement]:
    """Create 100 measurements with normally distributed m/z around 500."""
    import random
    random.seed(42)
    return [
        Measurement(index=i, fields={"mz": 500.0 + random.gauss(0, 50), "intensity": random.uniform(100, 10000)})
        for i in range(100)
    ]


@pytest.fixture
def hard_range_rule() -> Rule:
    """HARD rule: m/z must be between 100 and 200."""
    return Rule(
        id="R1",
        rule_type=RuleType.RANGE,
        fields=["mz"],
        params={"min": 100.0, "max": 200.0},
        description="m/z in [100,200]",
        severity=Severity.HARD,
        scope=RuleScope.INDIVIDUAL,
    )


@pytest.fixture
def soft_threshold_rule() -> Rule:
    """SOFT rule: intensity > 500."""
    return Rule(
        id="R2",
        rule_type=RuleType.THRESHOLD,
        fields=["intensity"],
        params={"operator": ">", "value": 500.0},
        description="intensity > 500",
        severity=Severity.SOFT,
        scope=RuleScope.INDIVIDUAL,
    )


@pytest.fixture
def spec_small(small_measurements: List[Measurement], hard_range_rule: Rule) -> ExperimentSpec:
    """ExperimentSpec with 10 measurements and one HARD range rule."""
    schema = ExperimentSchema(fields={"mz": "float", "intensity": "float"})
    return ExperimentSpec(
        name="test_small",
        description="small test dataset",
        technique="MS1",
        schema=schema,
        measurements=small_measurements,
        rules=[hard_range_rule],
    )


@pytest.fixture
def spec_medium(medium_measurements: List[Measurement], hard_range_rule: Rule, soft_threshold_rule: Rule) -> ExperimentSpec:
    """ExperimentSpec with 100 measurements, one HARD and one SOFT rule."""
    schema = ExperimentSchema(fields={"mz": "float", "intensity": "float"})
    return ExperimentSpec(
        name="test_medium",
        description="medium test dataset",
        technique="MS1",
        schema=schema,
        measurements=medium_measurements,
        rules=[hard_range_rule, soft_threshold_rule],
    )


# =============================================================================
# Tests for base_solver.py (mandatory removals)
# =============================================================================

class TestBaseSolver:
    """Test the static method for mandatory removal pre‑computation."""

    def test_mandatory_removals_simple(self, spec_small: ExperimentSpec) -> None:
        """Mandatory removals should include indices violating the HARD rule."""
        # In small_measurements, m/z values are 100,110,...,190 (all inside [100,200]) -> no violations
        mandatory = CSPSolver().get_mandatory_removals(spec_small)
        assert mandatory == set()

        # Add a measurement with m/z = 300 (outside range)
        spec_small.measurements.append(Measurement(index=10, fields={"mz": 300.0, "intensity": 1000}))
        mandatory = CSPSolver().get_mandatory_removals(spec_small)
        assert mandatory == {10}

    def test_mandatory_removals_ignores_soft_rules(self, spec_medium: ExperimentSpec) -> None:
        """Soft rule violations should NOT force mandatory removals."""
        mandatory = CSPSolver().get_mandatory_removals(spec_medium)
        # Only measurements with m/z outside [100,200] are mandatory. Let's count them.
        violators = [i for i, m in enumerate(spec_medium.measurements) if not (100 <= m.fields["mz"] <= 200)]
        assert mandatory == set(violators)
        # Soft rule (intensity > 500) is ignored because it's SOFT.


# =============================================================================
# Tests for csp_solver.py
# =============================================================================

class TestCSPSolver:
    """Test exact CSP solver for minimal anomaly detection."""

    def test_csp_no_anomalies(self, spec_small: ExperimentSpec) -> None:
        """If all measurements satisfy all HARD rules, result anomalies = []."""
        solver = CSPSolver(max_removals=10)
        result = solver.solve(spec_small)
        assert result.anomalies == []
        assert len(result.clean_dataset) == len(spec_small.measurements)
        assert result.solver_used == "CSP-BranchBound"

    def test_csp_single_anomaly(self, spec_small: ExperimentSpec) -> None:
        """Add one violating measurement - CSP should remove only that one."""
        # Add a bad measurement at index 10
        bad = Measurement(index=10, fields={"mz": 300.0, "intensity": 1000})
        spec_small.measurements.append(bad)
        solver = CSPSolver(max_removals=10)
        result = solver.solve(spec_small)
        assert result.anomalies == [10]  # index 10 (original Measurement.index)
        assert len(result.clean_dataset) == len(spec_small.measurements) - 1

    def test_csp_multiple_anomalies(self) -> None:
        """Create dataset where two measurements are outside range. CSP must remove both."""
        measurements = [
            Measurement(0, {"mz": 150, "intensity": 100}),
            Measurement(1, {"mz": 250, "intensity": 100}),  # bad
            Measurement(2, {"mz": 180, "intensity": 100}),
            Measurement(3, {"mz": 300, "intensity": 100}),  # bad
        ]
        rule = Rule(
            id="R", rule_type=RuleType.RANGE, fields=["mz"],
            params={"min": 100, "max": 200}, severity=Severity.HARD, description=""
        )
        schema = ExperimentSchema(fields={"mz": "float"})
        spec = ExperimentSpec(name="test", description="", technique="MS1", schema=schema,
                              measurements=measurements, rules=[rule])
        solver = CSPSolver(max_removals=10)
        result = solver.solve(spec)
        assert set(result.anomalies) == {1, 3}
        assert len(result.clean_dataset) == 2

    def test_csp_optimality_vs_bruteforce(self) -> None:
        """For n<=8, brute force all subsets to verify CSP finds minimal set."""
        # Create 8 measurements, 3 of which violate a simple rule.
        measurements = []
        for i in range(8):
            mz = 100 + i * 20
            # Violate if mz > 200
            measurements.append(Measurement(i, {"mz": mz, "intensity": 100}))
        rule = Rule(
            id="R", rule_type=RuleType.RANGE, fields=["mz"],
            params={"min": 100, "max": 200}, severity=Severity.HARD, description=""
        )
        schema = ExperimentSchema(fields={"mz": "float"})
        spec = ExperimentSpec(name="test", description="", technique="MS1", schema=schema,
                              measurements=measurements, rules=[rule])
        solver = CSPSolver(max_removals=10)
        result = solver.solve(spec)

        # Expected minimal removals: measurements with mz > 200 -> indices 6 (220) and 7 (240)
        assert set(result.anomalies) == {6, 7}

        # Brute force for n=8 to confirm minimality (only for this small case)
        import itertools
        n = len(measurements)
        optimal_k = None
        for k in range(n+1):
            for combo in itertools.combinations(range(n), k):
                clean = [m for i, m in enumerate(measurements) if i not in combo]
                engine = RuleEngine()
                if engine.is_feasible([rule], clean):
                    optimal_k = k
                    break
            if optimal_k is not None:
                break
        assert optimal_k == 2
        assert len(result.anomalies) == optimal_k

    def test_csp_max_removals_limit(self, spec_small: ExperimentSpec) -> None:
        """If more than max_removals are needed, solver raises RuntimeError."""
        # Add 5 bad measurements
        for i in range(5):
            spec_small.measurements.append(Measurement(index=100 + i, fields={"mz": 500.0, "intensity": 1000}))
        solver = CSPSolver(max_removals=3)  # too low
        with pytest.raises(RuntimeError, match="No feasible solution found"):
            solver.solve(spec_small)


# =============================================================================
# Tests for sa_solver.py
# =============================================================================

class TestSASolver:
    """Test Simulated Annealing solver (near‑optimal)."""

    def test_sa_no_anomalies(self, spec_small: ExperimentSpec) -> None:
        """If all data is clean, SA should remove nothing (or very few)."""
        solver = SimulatedAnnealingSolver(seed=42, max_iter=1000)
        result = solver.solve(spec_small)
        assert result.anomalies == []  # because all satisfy the rule
        assert len(result.clean_dataset) == len(spec_small.measurements)

    def test_sa_finds_solution(self, spec_small: ExperimentSpec) -> None:
        """Add one anomaly - SA should remove it (may also remove others, but must be feasible)."""
        bad = Measurement(index=10, fields={"mz": 300.0, "intensity": 1000})
        spec_small.measurements.append(bad)
        solver = SimulatedAnnealingSolver(seed=42, max_iter=2000, gamma=10.0)  # high gamma discourages extra removals
        result = solver.solve(spec_small)
        # Check that the final dataset is feasible (no HARD violations)
        engine = RuleEngine()
        assert engine.is_feasible(spec_small.rules, result.clean_dataset) is True
        # The anomaly should be among the removed indices
        assert 10 in result.anomalies

    def test_sa_cost_decreases(self, spec_medium: ExperimentSpec) -> None:
        """Cost history should show decreasing trend (not strictly, but overall)."""
        solver = SimulatedAnnealingSolver(seed=42, max_iter=3000)
        result = solver.solve(spec_medium)
        assert result.cost_history is not None
        # The best cost should be lower than or equal to initial cost (we can check first vs last)
        assert result.cost_history[0] >= result.cost_history[-1]

    def test_sa_respects_mandatory_removals(self, spec_small: ExperimentSpec) -> None:
        """SA should never re‑include a mandatory removal."""
        # Create a mandatory removal by adding an out‑of‑range measurement
        bad = Measurement(index=10, fields={"mz": 300.0, "intensity": 1000})
        spec_small.measurements.append(bad)
        solver = SimulatedAnnealingSolver(seed=42, max_iter=1000)
        result = solver.solve(spec_small)
        # The mandatory index 10 must be in anomalies
        assert 10 in result.anomalies

    def test_sa_deterministic_with_seed(self) -> None:
        """Same seed should produce identical results."""
        measurements = [Measurement(i, {"mz": 100 + i, "intensity": 100}) for i in range(20)]
        # Add one obvious anomaly
        measurements.append(Measurement(20, {"mz": 500, "intensity": 100}))
        rule = Rule(
            id="R", rule_type=RuleType.RANGE, fields=["mz"],
            params={"min": 100, "max": 200}, severity=Severity.HARD, description=""
        )
        schema = ExperimentSchema(fields={"mz": "float"})
        spec = ExperimentSpec(name="test", description="", technique="MS1", schema=schema,
                              measurements=measurements, rules=[rule])
        solver1 = SimulatedAnnealingSolver(seed=123, max_iter=2000)
        solver2 = SimulatedAnnealingSolver(seed=123, max_iter=2000)
        res1 = solver1.solve(spec)
        res2 = solver2.solve(spec)
        assert res1.anomalies == res2.anomalies
        assert res1.cost_history == res2.cost_history


# =============================================================================
# Tests for factory.py
# =============================================================================

class TestFactory:
    """Test solver creation from configuration."""

    @pytest.fixture
    def temp_config_file(self) -> Path:
        """Create a temporary config.yaml with solver section."""
        config = {
            "solver": {
                "active": "sa",
                "csp": {"max_removals": 100},
                "sa": {"T_initial": 2.0, "cooling": 0.99, "seed": 42}
            }
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.dump(config, f)
            return Path(f.name)

    def test_load_solver_config_ok(self, temp_config_file: Path) -> None:
        config = load_solver_config(temp_config_file)
        assert config["active"] == "sa"
        assert config["csp"]["max_removals"] == 100
        assert config["sa"]["T_initial"] == 2.0

    def test_load_solver_config_missing_section(self, tmp_path: Path) -> None:
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("other: value", encoding="utf-8")
        with pytest.raises(KeyError, match="Missing 'solver' section"):
            load_solver_config(config_file)

    def test_get_solver_from_config(self, temp_config_file: Path) -> None:
        solver = get_solver(config_path=temp_config_file)  # reads active = 'sa'
        assert isinstance(solver, SimulatedAnnealingSolver)
        assert solver.T_initial == 2.0
        assert solver.cooling == 0.99
        assert solver.seed == 42

    def test_get_solver_with_override(self, temp_config_file: Path) -> None:
        solver = get_solver(name="csp", config_path=temp_config_file, max_removals=200)
        assert isinstance(solver, CSPSolver)
        assert solver.max_removals == 200  # overrides config

    def test_get_solver_unknown(self, temp_config_file: Path) -> None:
        with pytest.raises(ValueError, match="Unknown solver name: unknown"):
            get_solver(name="unknown", config_path=temp_config_file)


# =============================================================================
# Integration: CSP vs SA on medium problem
# =============================================================================

class TestSolverComparison:
    """Compare CSP (exact) and SA (heuristic) on a small problem where optimal is known."""

    def test_csp_vs_sa_on_small_problem(self) -> None:
        """Create a problem with 12 measurements, 2 mandatory anomalies, 2 optional."""
        measurements = []
        # 10 good measurements (mz in 100-200)
        for i in range(10):
            measurements.append(Measurement(i, {"mz": 120 + i * 8, "intensity": 100}))
        # 2 mandatory anomalies (mz > 200)
        measurements.append(Measurement(10, {"mz": 300, "intensity": 100}))
        measurements.append(Measurement(11, {"mz": 350, "intensity": 100}))
        # Add 2 measurements that are borderline (mz=199 and 201) - only 201 violates
        measurements.append(Measurement(12, {"mz": 199, "intensity": 100}))
        measurements.append(Measurement(13, {"mz": 201, "intensity": 100}))

        rule = Rule(
            id="R", rule_type=RuleType.RANGE, fields=["mz"],
            params={"min": 100, "max": 200}, severity=Severity.HARD, description=""
        )
        schema = ExperimentSchema(fields={"mz": "float"})
        spec = ExperimentSpec(name="test", description="", technique="MS1", schema=schema,
                              measurements=measurements, rules=[rule])

        # CSP exact solution: must remove indices 10,11,13 (since 201 violates). That's 3 removals.
        csp = CSPSolver(max_removals=10)
        result_csp = csp.solve(spec)
        assert set(result_csp.anomalies) == {10, 11, 13}

        # SA solution: should also remove at least those three (maybe more but must be feasible)
        sa = SimulatedAnnealingSolver(seed=42, max_iter=3000, gamma=2.0)
        result_sa = sa.solve(spec)
        engine = RuleEngine()
        assert engine.is_feasible(spec.rules, result_sa.clean_dataset) is True
        # The mandatory indices (10,11) must be removed
        assert 10 in result_sa.anomalies and 11 in result_sa.anomalies
        # The borderline 201 should also be removed for feasibility
        assert 13 in result_sa.anomalies
        # SA should not remove more than, say, 5 (extra slack)
        assert len(result_sa.anomalies) <= 5


# =============================================================================
# Run tests if executed directly
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])