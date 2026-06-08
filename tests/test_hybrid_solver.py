"""
Unit tests for the hybrid solver.

This test suite verifies:

- CSP timeout and fallback to SA.
- Lower bound penalty: SA must remove at least lower_bound items.
- Plateau detection and restarts (using a controlled hard problem).
- Energy function correctness.
- Random mask generation respects mandatory removals and lower bound.
- Hybrid solver returns a feasible solution (all HARD rules satisfied).

All tests use real data from MassSpecSimulator and real rules.
No mocks are used.
"""

import time
import re
import pytest
from typing import List, Set

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from domain.models import ExperimentSpec, ExperimentSchema, Measurement, Rule, RuleType, Severity, RuleScope
from domain.generator import MassSpecSimulator
from rules.engine import RuleEngine
from rules.loader import load_rules
from solvers.hybrid_solver import HybridSolver


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def engine() -> RuleEngine:
    return RuleEngine()


@pytest.fixture
def simple_ms1_spec() -> ExperimentSpec:
    """Create a small MS1 dataset with a trivial HARD rule (m/z range)."""
    sim = MassSpecSimulator(seed=42)
    measurements, _ = sim.generate_ms1(n=30, anomaly_rate=0.0)  # clean data

    rule_dict = {
        "id": "R_mz",
        "rule_type": "range",
        "fields": ["mz"],
        "params": {"min": 100, "max": 1000},
        "description": "m/z in [100,1000]",
        "severity": "hard",
        "scope": "individual",
    }
    rules = load_rules([rule_dict])
    schema = ExperimentSchema(fields={"mz": "float"})
    return ExperimentSpec(
        name="test_ms1",
        description="",
        technique="MS1",
        schema=schema,
        measurements=measurements,
        rules=rules,
    )

@pytest.fixture
def difficult_spec() -> ExperimentSpec:
    """
    Create a dataset that is hard for CSP (global monotonic rule).
    CSP has no mandatory removals -> must explore many combinations.
    """
    sim = MassSpecSimulator(seed=123)
    # Generate 100 measurements with random retention times (not monotonic)
    measurements, _ = sim.generate_ms1(n=100, anomaly_rate=0.0, inject_global=False)
    # But generate_ms1 already produces increasing RT by design. We'll manually shuffle RTs to break monotonicity.
    import random
    random.seed(123)
    for m in measurements:
        m.fields["rt"] = random.uniform(0, 100)  # random RTs

    # Global rule: RT must be strictly increasing (monotonic)
    rule_dict = {
        "id": "R_monotonic",
        "rule_type": "monotonic",
        "fields": ["rt"],
        "params": {"order": "increasing"},
        "description": "retention time must increase",
        "severity": "hard",
        "scope": "global",
    }
    rules = load_rules([rule_dict])
    schema = ExperimentSchema(fields={"rt": "float"})
    return ExperimentSpec(
        name="difficult",
        description="hard problem for CSP",
        technique="MS1",
        schema=schema,
        measurements=measurements,
        rules=rules,
    )


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------

def count_removals(mask: List[bool]) -> int:
    return mask.count(False)


def all_hard_rules_satisfied(spec: ExperimentSpec, clean: List[Measurement]) -> bool:
    engine = RuleEngine()
    return engine.is_feasible(spec.rules, clean)


# ----------------------------------------------------------------------
# Tests for random mask generation
# ----------------------------------------------------------------------

def test_random_mask_respects_mandatory_and_lower_bound() -> None:
    """_random_mask must always keep mandatory indices False and remove at least lower_bound."""
    n = 10
    mandatory = {2, 5, 7}
    lower_bound = 5
    solver = HybridSolver(time_limit_csp=0.1, max_removals_csp=10)

    mask = solver._random_mask(n, mandatory, lower_bound, random_choose=False)
    # Mandatory indices must be False
    for idx in mandatory:
        assert mask[idx] is False
    # Total removals >= lower_bound
    removals = count_removals(mask)
    assert removals >= lower_bound

    # With random_choose=True, still must respect mandatory and lower bound
    mask2 = solver._random_mask(n, mandatory, lower_bound, random_choose=True)
    for idx in mandatory:
        assert mask2[idx] is False
    assert count_removals(mask2) >= lower_bound


# ----------------------------------------------------------------------
# Tests for energy function (with lower bound penalty)
# ----------------------------------------------------------------------

def test_energy_penalty_for_low_removals(simple_ms1_spec: ExperimentSpec) -> None:
    solver = HybridSolver()
    n = len(simple_ms1_spec.measurements)
    lower_bound = 10

    # Mask with removals = 5 (< lower_bound)
    mask_low = [True] * n
    for i in range(5):
        mask_low[i] = False
    e_low = solver._energy(mask_low, simple_ms1_spec, lower_bound)

    # Mask with removals = 15 (>= lower_bound)
    mask_ok = [True] * n
    for i in range(15):
        mask_ok[i] = False
    e_ok = solver._energy(mask_ok, simple_ms1_spec, lower_bound)

    # Low removals should have higher energy due to penalty
    assert e_low > e_ok

    # Also check that removals count is penalised: removal_cost = gamma * (removals - lower_bound)
    # In the energy function, removal_cost uses over_removals = max(0, removals - lower_bound)
    # So the slope changes at lower_bound.
    mask_exact = [True] * n
    for i in range(lower_bound):
        mask_exact[i] = False
    e_exact = solver._energy(mask_exact, simple_ms1_spec, lower_bound)
    # Exact bound should be lower than lower bound (because no penalty and no over-removal)
    assert e_exact < e_low
    # It might be equal or slightly higher than e_ok? Not needed, but ensure no negative.


# ----------------------------------------------------------------------
# Test CSP timeout and fallback to SA
# ----------------------------------------------------------------------

def test_hybrid_fallback_to_sa(difficult_spec: ExperimentSpec) -> None:
    """With very short CSP timeout, solver must fallback to SA."""
    solver = HybridSolver(
        time_limit_csp=0.01,          # tiny timeout
        max_removals_csp=30,
        sa_kwargs={"max_iter": 50000, "cooling": 0.995, "alpha": 500.0},  # strong rule weight
        plateau_iterations=500,
        max_restarts=3,
    )
    t0 = time.perf_counter()
    result = solver.solve(difficult_spec)
    elapsed = time.perf_counter() - t0

    # Solver must return a result (feasible)
    assert result is not None
    assert "Hybrid(CSP->SA" in result.solver_used  # indicates fallback
    # All HARD rules must be satisfied
    assert all_hard_rules_satisfied(difficult_spec, result.clean_dataset)
    # Should have run within reasonable time (even with SA)
    assert elapsed < 20

# ----------------------------------------------------------------------
# Test that CSP returns optimal solution when possible
# ----------------------------------------------------------------------

def test_hybrid_csp_optimal(simple_ms1_spec: ExperimentSpec) -> None:
    """For easy problem, CSP finds optimal solution and returns it directly."""
    solver = HybridSolver(
        time_limit_csp=5.0,   # plenty of time
        max_removals_csp=30,
    )
    result = solver.solve(simple_ms1_spec)
    assert "Hybrid(CSP-optimal" in result.solver_used
    assert all_hard_rules_satisfied(simple_ms1_spec, result.clean_dataset)
    # With clean data, optimal removal count = 0
    assert len(result.anomalies) == 0


# ----------------------------------------------------------------------
# Test plateau detection and restarts (using a controlled hard problem)
# ----------------------------------------------------------------------

def test_hybrid_plateau_restart(difficult_spec: ExperimentSpec) -> None:
    """
    Configure a very low plateau_iterations and force the solver
    to restart at least once. Verify that restarts happened.
    """
    solver = HybridSolver(
        time_limit_csp=0.01,
        max_removals_csp=30,
        sa_kwargs={"max_iter": 5000, "cooling": 0.995, "T_initial": 1.0},
        plateau_iterations=5,
        restart_temperature_multiplier=1.5,
        max_restarts=2,
        violation_penalisation=100.0,
    )
    result = solver.solve(difficult_spec)
    # Extract restarts count using regex
    match = re.search(r'restarts=(\d+)', result.solver_used)
    assert match is not None, f"'restarts=' not found in {result.solver_used}"
    restarts = int(match.group(1))
    assert restarts >= 1
    assert all_hard_rules_satisfied(difficult_spec, result.clean_dataset)

# ----------------------------------------------------------------------
# Test lower bound enforcement (SA must remove at least lower_bound)
# ----------------------------------------------------------------------

def test_hybrid_lower_bound_enforced(difficult_spec: ExperimentSpec) -> None:
    """
    Even if SA would prefer fewer removals, the lower bound penalty should
    force it to remove at least lower_bound items (which comes from CSP lower_bound
    or mandatory removals count). We test by inspecting the result's removal count.
    """
    solver = HybridSolver(
        time_limit_csp=0.01,
        max_removals_csp=30,
        sa_kwargs={"max_iter": 30000, "gamma": 0.01, "alpha": 500.0},  # low removal cost to see if penalty works
        plateau_iterations=1000,
        max_restarts=1,   # no restarts
        violation_penalisation=10000.0,  # very high penalty
    )
    result = solver.solve(difficult_spec)

    # Extract lower_bound from solver_used
    match = re.search(r'lower_bound=(\d+)', result.solver_used)
    assert match is not None, f"lower_bound not found in {result.solver_used}"
    lower_bound = int(match.group(1))

    removals = len(result.anomalies)
    assert removals >= lower_bound, f"Removals < lower_bound ({removals} < {lower_bound})"
    assert all_hard_rules_satisfied(difficult_spec, result.clean_dataset), "Invalid solution returned"


# ----------------------------------------------------------------------
# Test that hybrid solver respects mandatory removals
# ----------------------------------------------------------------------

def test_hybrid_mandatory_removals_always_removed(simple_ms1_spec: ExperimentSpec) -> None:
    """Measurements that individually violate a HARD rule must always be removed."""
    # Append a bad measurement with index = current length (to keep alignment)
    bad_index = len(simple_ms1_spec.measurements)
    bad_meas = Measurement(index=bad_index, fields={"mz": 2000.0, "intensity": 1000, "noise": 100, "snr": 10, "rt": 0})
    simple_ms1_spec.measurements.append(bad_meas)
    # This bad measurement is mandatory
    solver = HybridSolver(time_limit_csp=1.0)
    result = solver.solve(simple_ms1_spec)
    # The bad measurement's index must be in anomalies
    assert bad_index in result.anomalies
    assert all_hard_rules_satisfied(simple_ms1_spec, result.clean_dataset)


# ----------------------------------------------------------------------
# Difficult problem test: CSP times out, SA with restarts finds solution
# ----------------------------------------------------------------------

@pytest.mark.slow
def test_hybrid_difficult_problem() -> None:
    """
    Create a truly difficult problem:
        - 150 measurements
        - Strict rules (m/z range, SNR threshold, intensity positive)
        - CSP timeout = 2 seconds (very short)
        - SA must solve with restarts.
    """
    sim = MassSpecSimulator(seed=999)
    measurements, gt = sim.generate_ms1(n=150, anomaly_rate=0.15, inject_global=False)

    # Multiple HARD rules
    rules_dict = [
        {
            "id": "R_mz",
            "rule_type": "range",
            "fields": ["mz"],
            "params": {"min": 200, "max": 900},
            "severity": "hard",
        },
        {
            "id": "R_snr",
            "rule_type": "threshold",
            "fields": ["snr"],
            "params": {"operator": ">", "value": 5.0},
            "severity": "hard",
        },
        {
            "id": "R_intensity",
            "rule_type": "threshold",
            "fields": ["intensity"],
            "params": {"operator": ">", "value": 0.0},
            "severity": "hard",
        },
    ]
    rules = load_rules(rules_dict)
    schema = ExperimentSchema(fields={"mz": "float", "snr": "float", "intensity": "float"})
    spec = ExperimentSpec(
        name="difficult_large",
        description="150 rows, 3 hard rules",
        technique="MS1",
        schema=schema,
        measurements=measurements,
        rules=rules,
    )

    solver = HybridSolver(
        time_limit_csp=2.0,
        max_removals_csp=50,
        sa_kwargs={"max_iter": 20000, "cooling": 0.995, "T_initial": 1.0},
        plateau_iterations=500,
        restart_temperature_multiplier=2.0,
        max_restarts=3,
        violation_penalisation=1000.0,
    )
    t0 = time.perf_counter()
    result = solver.solve(spec)
    elapsed = time.perf_counter() - t0

    print(f"Difficult problem solved in {elapsed:.2f}s, removals={len(result.anomalies)}")
    # Must be feasible
    assert all_hard_rules_satisfied(spec, result.clean_dataset)
    # Should have used SA fallback (CSP timeout)
    assert "CSP->SA" in result.solver_used
    # Restarts should have happened (maybe not if solution found quickly)
    # We don't enforce >0 restarts, but we check that solver_used contains "restarts="
    assert "restarts=" in result.solver_used
    # Time should be reasonable (< 30 seconds)
    assert elapsed < 30


# ----------------------------------------------------------------------
# Run tests if executed directly
# ----------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])