"""
Hybrid solver: CSP with time limit, then Simulated Annealing with lower bound.

This solver combines the exactness of CSP (for small search spaces) with the
scalability of SA. It runs CSP up to a user-defined time limit. If CSP finds
a solution, it returns it (optimal). If not, it extracts a lower bound on the
number of removals needed (the smallest k that CSP had not yet explored when
timeout occurred) and passes that information to SA, which then searches for
a solution with at least that many removals (by adding a penalty term). Restarts
search from random state if an energy plateau is reach to improve exploration.

All implementation is self-contained; no modifications to existing solvers are
required, even if it means duplicating some logic.
"""

import time
import random
import math
from itertools import combinations
from typing import Any, Dict, List, Optional, Set

from domain.models import ExperimentSpec, AnomalyResult
from rules.engine import RuleEngine
from solvers.base_solver import AnomalySolver
from solvers.sa_solver import SimulatedAnnealingSolver


class HybridSolver(AnomalySolver):
    """
    Hybrid solver: CSP -> SA with time limit, lower bound, and plateau-based restarts.

    Parameters
    ----------
    time_limit_csp : float, default=15.0
        Maximum time (seconds) to run CSP before switching to SA.
    max_removals_csp : int, default=50
        Maximum removals CSP will explore (safety bound).
    sa_kwargs : dict, optional
        Parameters to pass to SimulatedAnnealingSolver (e.g., alpha, beta, gamma).
    plateau_iterations : int, default=500
        Number of consecutive iterations without energy improvement to trigger a restart.
    restart_temperature_multiplier : float, default=2.0
        Factor to multiply the current temperature by when restarting.
    max_restarts : int, default=3
        Maximum number of restarts allowed.
    """

    def __init__(
        self,
        time_limit_csp: float = 15.0,
        max_removals_csp: int = 50,
        sa_kwargs: Optional[Dict[str, Any]] = None,
        plateau_iterations: int = 500,
        restart_temperature_multiplier: float = 2.0,
        max_restarts: int = 3,
        violation_penalisation: float = 100.0,
    ):
        super().__init__()
        self.time_limit_csp = time_limit_csp
        self.max_removals_csp = max_removals_csp

        # Default SA parameters
        default_sa = {
            "T_initial": 1.0,
            "T_final": 0.001,
            "cooling": 0.999,
            "max_iter": 250000,
            "alpha": 100.0,
            "beta": 10.0,
            "gamma": 1.0,
            "swap_prob": 0.2,
        }
        if sa_kwargs:
            default_sa.update(sa_kwargs)
        self.sa_args = default_sa

        self.plateau_iterations = plateau_iterations
        self.restart_temperature_multiplier = restart_temperature_multiplier
        self.max_restarts = max_restarts
        self.violation_penalisation = violation_penalisation
        self.engine = RuleEngine()

    # ------------------------------------------------------------------
    # CSP logic
    # ------------------------------------------------------------------
    def _get_clean_measurements(self, spec: ExperimentSpec, to_remove: Set[int]) -> List:
        """Helper to get the cleaned dataset after removals."""
        return [m for i, m in enumerate(spec.measurements) if i not in to_remove]
    
    def _get_clean_measurements_by_mask(self, spec: ExperimentSpec, mask: List[bool]) -> List:
        """Helper to get the cleaned dataset after removals."""
        return [m for i, m in enumerate(spec.measurements) if mask[i]]

    def _csp_search_with_timeout(
        self, spec: ExperimentSpec, timeout: float
    ) -> tuple[Optional[AnomalyResult], int, int]:
        """Execute CSP search with timeout

        Args:
            spec (ExperimentSpec): experiment specifications
            timeout (float): max search time

        Returns:
            tuple[Optional[AnomalyResult], int, int]: [<search_result>, <last_explored>, <iterations_performed>]
        """
        t0 = time.perf_counter()
        measurements = spec.measurements
        n = len(measurements)
        iterations = 0

        forced = self.get_mandatory_removals(spec)
        forced_list = sorted(forced)
        max_removals = max(min(n, len(forced_list) + 10), self.max_removals_csp)

        for k in range(len(forced_list), max_removals + 1):
            if time.perf_counter() - t0 > timeout:
                return None, k - 1, iterations

            remaining_needed = k - len(forced_list)
            if remaining_needed < 0:
                continue
            free_indices = [i for i in range(n) if i not in forced]
            if remaining_needed == 0:
                combos = [forced_list]
            else:
                combos = [
                    forced_list + list(extra)
                    for extra in combinations(free_indices, remaining_needed)
                ]

            for to_remove in combos:
                iterations += 1
                if time.perf_counter() - t0 > timeout:
                    return None, k - 1, iterations

                to_remove_set = set(to_remove)
                clean = self._get_clean_measurements(spec, to_remove_set)
                if self.engine.is_feasible(spec.rules, clean):
                    anomaly_indices = [measurements[i].index for i in to_remove]
                    result = AnomalyResult(
                        anomalies=anomaly_indices,
                        clean_dataset=clean,
                        violations_per_rule=self.engine.all_violations(spec.rules, clean),
                        explanations={},
                        solver_used="HybridCSP ",
                        iterations=iterations,
                        elapsed_seconds=time.perf_counter() - t0,
                    )
                    return result, k, iterations

        return None, max_removals, iterations

    # ------------------------------------------------------------------
    # SA in reduced space (with plateau detection and restarts)
    # ------------------------------------------------------------------

    def _energy(self, mask: List[bool], spec: ExperimentSpec, lower_bound: int) -> float:
        """
        Compute the total cost of a candidate solution penalizing removal count < lower_bound.

        Parameters
        ----------
        mask : list[bool]
            True = keep measurement, False = remove.
        spec : ExperimentSpec
            Experiment definition.
        lower_bound : int
            Minimum removals required

        Returns
        -------
        float
            Total energy (lower is better).
        """
        active = [m for m, keep in zip(spec.measurements, mask) if keep]
        rule_cost = self.engine.cost(
            spec.rules, active, alpha=self.sa_args["alpha"], beta=self.sa_args["beta"]
        )
        removals = mask.count(False)
        over_removals = max(0, removals - lower_bound)
        removal_cost = self.sa_args["gamma"] * over_removals
        e = rule_cost + removal_cost
        if removals < lower_bound:
            e += self.violation_penalisation * (lower_bound - removals)
        return e

    def _random_mask(self, n: int, mandatory: Set[int], lower_bound: int, random_choose: bool = False) -> List[bool]:
        """
        Generate a random mask respecting mandatory removals and lower bound.

        Parameters
        ----------
        n : int
            Number of measurements.
        mandatory : set[int]
            Indices of mandatory removals.
        lower_bound : int
            Minimum removals required
        random_choose : bool, default=False
            If True, randomly choose which free indices to remove (while respecting lower_bound). 
            If False, keep all free indices (only mandatory removals).

        Returns
        -------
        list[bool]
            Random mask with mandatory removals and at least lower_bound total removals.
        """
        mask = [False] * n
        free = [i for i in range(n) if i not in mandatory]
        needed = max(0, lower_bound - len(mandatory))
        if needed > len(free):
            needed = len(free)
        to_remove = random.sample(free, needed) if needed > 0 else []
        for i in free:
            if i in to_remove:
                mask[i] = False
            else:
                mask[i] = random.choice([True, False]) if random_choose else True
        return mask

    def _sa_in_reduced_space(
        self,
        spec: ExperimentSpec,
        mandatory_removals: Set[int],
        lower_bound: int,
    ) -> AnomalyResult:
        """
        Run Simulated Annealing in the reduced space:
            - Mandatory removals are always removed (mask = False).
            - Lower bound penalty ensures at least `lower_bound` total removals.
            - Plateau detection triggers restarts with temperature reset.
        """
        n = len(spec.measurements)
        free_indices = [i for i in range(n) if i not in mandatory_removals]

        # Initial mask: keep all free indices
        current = self._random_mask(n, mandatory_removals, lower_bound)
        e_curr = self._energy(current, spec, lower_bound)

        # Track best solution
        best = current.copy()
        e_best = e_curr
        best_is_sol = self.engine.is_feasible(spec.rules, self._get_clean_measurements_by_mask(spec, best))

        # SA parameters
        T = self.sa_args["T_initial"]
        T_final = self.sa_args["T_final"]
        cooling = self.sa_args["cooling"]
        max_iter = self.sa_args["max_iter"]
        swap_prob = self.sa_args["swap_prob"]

        # Restart counters
        restarts_used = 0
        plateau_counter = 0
        last_improvement_energy = e_best

        # Neighbour operators (flip and swap)
        def flip(mask):
            new = mask.copy()
            i = random.choice(free_indices)  # only free indices can change
            new[i] = not new[i]
            return new

        def swap(mask):
            new = mask.copy()
            i, j = random.sample(free_indices, 2)
            new[i], new[j] = new[j], new[i]
            return new

        history = []

        for it in range(max_iter):
            # Generate neighbour
            if random.random() < swap_prob:
                candidate = swap(current)
            else:
                candidate = flip(current)

            e_cand = self._energy(candidate, spec, lower_bound)
            delta = e_cand - e_curr

            # Accept / reject
            if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-10)):
                current = candidate
                e_curr = e_cand
                plateau_counter = 0  # reset plateau counter on any accepted move
                last_improvement_energy = e_curr
            else:
                plateau_counter += 1

            # Update best
            cand_is_sol = self.engine.is_feasible(spec.rules, self._get_clean_measurements_by_mask(spec, candidate))
            if best_is_sol:
                if e_cand < e_best and cand_is_sol:
                    e_best = e_cand
                    best = candidate.copy()
            else:
                if e_cand < e_best or cand_is_sol:
                    e_best = e_cand
                    best = candidate.copy()
                    best_is_sol = cand_is_sol

            # Geometric cooling or plateau detection after each Monte Carlo step through the entire solution space
            if it % n == 0:
                # Regular geometric cooling
                T *= cooling

                # Plateau detection and restart
                if plateau_counter >= self.plateau_iterations or T < T_final:
                    if  restarts_used < self.max_restarts:
                        restarts_used += 1
                        # Increase temperature
                        T *= self.restart_temperature_multiplier
                        # Generate a new random state
                        current = self._random_mask(n, mandatory_removals, lower_bound, random_choose=True)
                        e_curr = self._energy(current, spec, lower_bound)
                        last_improvement_energy = e_curr    
                        plateau_counter = 0
                    else:
                        history.append(e_best)
                        break  # max restarts reached, stop the search

            # Record progress
            if it % (5 * n) == 0:
                history.append(e_best)

        # Build result from best mask
        if best_is_sol:
            anomalies = [spec.measurements[i].index for i, keep in enumerate(best) if not keep]
            clean = [m for m, keep in zip(spec.measurements, best) if keep]
        else:
            anomalies = [spec.measurements[i].index for i in range(n)]
            clean = [] # fallback to worst case if no solution found (should be rare due to penalty)
        return AnomalyResult(
            anomalies=anomalies,
            clean_dataset=clean,
            violations_per_rule=self.engine.all_violations(spec.rules, clean),
            explanations={},
            solver_used=f"restarts={restarts_used}",
            iterations=it + 1,
            cost_history=history,
            elapsed_seconds=0.0,  # not tracked per restart, but overall time will be measured in solve()
        )

    # ------------------------------------------------------------------
    # Main solve method
    # ------------------------------------------------------------------

    def solve(self, spec: ExperimentSpec, free_indices: Optional[List[int]] = None) -> AnomalyResult:
        # Step 1: CSP with timeout
        mandatory = self.get_mandatory_removals(spec)
        solution, lower_bound, iterations_csp = self._csp_search_with_timeout(spec, self.time_limit_csp)
        if solution is not None:
            solution.solver_used = f"Hybrid(CSP-optimal, mandatory_removals={len(mandatory)}, removals={len(solution.anomalies)}, iterations= {iterations_csp})"
            return solution

        # Step 2: No solution found; use lower bound and mandatory removals
        lower_bound = max(lower_bound, len(mandatory))
        result = self._sa_in_reduced_space(spec, mandatory, lower_bound)
        result.solver_used = f"Hybrid(CSP->SA, mandatory_removals={len(mandatory)}, csp_iterations= {iterations_csp}, lower_bound={lower_bound}, {result.solver_used})"

        return result