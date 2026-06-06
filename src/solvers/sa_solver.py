"""
Simulated Annealing solver for anomaly detection.

This is the recommended solver for large datasets (n > 200). It finds
high‑quality (near‑optimal) solutions quickly.

Energy function:
    E(S) = α * Σ(hard violations * weight)
         + β * Σ(soft violations * weight)
         + γ * |removed measurements|

Neighbourhood operators:
    - flip(i) : toggle the status of measurement i.
    - swap(i, j) : exchange statuses of i and j (exploration).

Cooling schedule: geometric T(t) = T0 * cooling^t.

The solver stops when T < T_final or max_iterations reached.
"""

import math
import random
import time
from typing import List, Optional, Set

from domain.models import ExperimentSpec, AnomalyResult
from rules.engine import RuleEngine
from solvers.base_solver import AnomalySolver


class SimulatedAnnealingSolver(AnomalySolver):
    """
    Simulated Annealing solver for anomaly detection.

    Parameters
    ----------
    T_initial : float, default=1.0
        Initial temperature.
    T_final : float, default=0.001
        Stopping temperature.
    cooling : float, default=0.995
        Geometric cooling factor.
    max_iter : int, default=15000
        Maximum number of iterations.
    alpha : float, default=100.0
        Weight multiplier for HARD rule violations.
    beta : float, default=10.0
        Weight multiplier for SOFT rule violations.
    gamma : float, default=1.0
        Cost per removed measurement.
    swap_prob : float, default=0.2
        Probability of using swap instead of flip operator.
    seed : Optional[int], default=None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        T_initial: float = 1.0,
        T_final: float = 0.001,
        cooling: float = 0.995,
        max_iter: int = 15_000,
        alpha: float = 100.0,
        beta: float = 10.0,
        gamma: float = 1.0,
        swap_prob: float = 0.2,
        seed: Optional[int] = None,
    ):
        self.T_initial = T_initial
        self.T_final = T_final
        self.cooling = cooling
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.swap_prob = swap_prob
        self.engine = RuleEngine()
        if seed is None:
            self.seed = random.seed(seed)
        else:
            self.seed = seed
        random.seed(self.seed)

    # ------------------------------------------------------------------
    # Energy function
    # ------------------------------------------------------------------

    def _energy(self, mask: List[bool], spec: ExperimentSpec) -> float:
        """
        Compute the total cost of a candidate solution.

        Parameters
        ----------
        mask : list[bool]
            True = keep measurement, False = remove.
        spec : ExperimentSpec
            Experiment definition.

        Returns
        -------
        float
            Total energy (lower is better).
        """
        active = [m for m, keep in zip(spec.measurements, mask) if keep]
        rule_cost = self.engine.cost(
            spec.rules, active, alpha=self.alpha, beta=self.beta
        )
        removal_cost = self.gamma * mask.count(False)
        return rule_cost + removal_cost

    # ------------------------------------------------------------------
    # Neighbourhood operators
    # ------------------------------------------------------------------

    def _flip(self, mask: List[bool], free: List[int] = []) -> List[bool]:
        """Flip the status of a random measurement."""
        new = mask.copy()

        i = random.randrange(len(mask))
        if free:
            i = random.choice(free)

        new[i] = not new[i]
        return new

    def _swap(self, mask: List[bool], free: List[int] = []) -> List[bool]:
        """Swap the statuses of two random measurements."""
        new = mask.copy()

        i, j = i, j = random.sample(range(len(mask)), 2)
        if free:
            i, j = random.sample(free, 2)

        new[i], new[j] = new[j], new[i]
        return new

    def _neighbor(self, mask: List[bool], free: List[int] = []) -> List[bool]:
        """Generate a neighbour solution using flip or swap."""
        if random.random() < self.swap_prob:
            return self._swap(mask, free)
        return self._flip(mask, free)

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------

    def solve(self, spec: ExperimentSpec, free_indices: List[int] = []) -> AnomalyResult:
        """
        Run Simulated Annealing to find a near‑optimal set of anomalies.

        Returns
        -------
        AnomalyResult
            With solver_used = "SimulatedAnnealing".
        """
        t0 = time.perf_counter()
        n = len(spec.measurements)

        # Pre‑compute mandatory removals based on individual HARD rule violations
        if not free_indices:
            free_indices = [i for i in range(n) if i not in self.get_mandatory_removals(spec)]

        # Initial solution: keep all measurements
        current = [False] * n
        for i in free_indices:
            current[i] = True
        e_curr = self._energy(current, spec)
        best = current.copy()
        e_best = e_curr

        T = self.T_initial
        history = [e_curr]
        iteration = 0

        for it in range(self.max_iter):
            if T < self.T_final:
                break
            
            candidate = self._neighbor(current, free_indices)
            e_cand = self._energy(candidate, spec)
            delta = e_cand - e_curr

            # Accept if better or with probability exp(-delta/T)
            if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-10)):
                current = candidate
                e_curr = e_cand

            if e_curr < e_best:
                e_best = e_curr
                best = current.copy()

            if it % len(current) == 0:
                T *= self.cooling # Geometric cooling only after a Monte Carlo step through the entire solution space

            iteration = it + 1

            # Record progress occasionally
            if it % (5 * len(current)) == 0:
                history.append(e_best)

        # Extract anomalies from the best solution
        anomalies = [
            spec.measurements[i].index for i, keep in enumerate(best) if not keep
        ]
        clean = [m for m, keep in zip(spec.measurements, best) if keep]

        return AnomalyResult(
            anomalies=anomalies,
            clean_dataset=clean,
            violations_per_rule=self.engine.all_violations(spec.rules, clean),
            explanations={},
            solver_used="SimulatedAnnealing",
            iterations=iteration,
            cost_history=history,
            elapsed_seconds=time.perf_counter() - t0,
        )