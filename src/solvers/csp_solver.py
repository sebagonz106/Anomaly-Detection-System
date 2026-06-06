"""
CSP solver with branch-and-bound for exact anomaly detection.

This solver guarantees the minimal set of measurements to remove
in order to satisfy all HARD rules. It explores combinations in
increasing size and stops at the first feasible solution.

Recommended for n < 200 or when optimality is required (benchmarking).

Strategy:
    1. Pre-analysis: measurements that violate any individual HARD rule
       are forced candidates (mandatory removals). They are prioritised.
    2. The search iterates over combination sizes k = 0 ... n.
    3. Combinations that include all forced candidates are explored first.
    4. The first feasible solution is optimal (minimal removals).
"""

from itertools import combinations
from typing import List
import time

from domain.models import ExperimentSpec, AnomalyResult
from rules.engine import RuleEngine
from solvers.base_solver import AnomalySolver


class CSPSolver(AnomalySolver):
    """
    Exact CSP solver that finds the smallest set of anomalies.

    Parameters
    ----------
    max_removals : int, default=50
        Safety limit: stop searching if no solution found within this
        many removals.
    """

    def __init__(self, max_removals: int = 50):
        self.max_removals = max_removals
        self.engine = RuleEngine()

    def solve(self, spec: ExperimentSpec, free_indices: List[int] = []) -> AnomalyResult:
        """
        Find the minimal set of anomalies using branch-and-bound.

        Returns
        -------
        AnomalyResult
            With solver_used = "CSP-BranchBound".

        Raises
        ------
        RuntimeError
            If no feasible solution found within self.max_removals.
        """
        t0 = time.perf_counter()
        measurements = spec.measurements
        n = len(measurements)
        iterations = 0

        forced = self.get_mandatory_removals(spec)
        forced_list = sorted(forced)

        # Search increasing k
        for k in range(len(forced_list), n + 1):
            if k > self.max_removals:
                break

            # Generate combinations that include all forced removals
            # Forced set must be a subset of the combination
            remaining_needed = k - len(forced_list)
            if remaining_needed < 0:
                continue

            # Indices not forced
            free_indices = [i for i in range(n) if i not in forced]

            # If we need to pick extra indices from free_indices
            if remaining_needed == 0:
                combos = [forced_list]
            else:
                combos = [
                    forced_list + list(extra)
                    for extra in combinations(free_indices, remaining_needed)
                ]

            for to_remove in combos:
                iterations += 1
                to_remove_set = set(to_remove)
                clean = [m for i, m in enumerate(measurements) if i not in to_remove_set]

                if self.engine.is_feasible(spec.rules, clean):
                    anomaly_indices = [measurements[i].index for i in to_remove]
                    return AnomalyResult(
                        anomalies=anomaly_indices,
                        clean_dataset=clean,
                        violations_per_rule=self.engine.all_violations(spec.rules, clean),
                        explanations={},
                        solver_used="CSP-BranchBound",
                        iterations=iterations,
                        elapsed_seconds=time.perf_counter() - t0,
                    )

        raise RuntimeError(
            f"No feasible solution found after removing ≤ {self.max_removals} measurements. "
            "Consider using SimulatedAnnealingSolver with soft rules, or increase max_removals."
        )