"""
Abstract base class for all anomaly detection solvers.

This module defines the common interface that every solver (CSP, Simulated Annealing,
or future implementations) must implement.

The solvers operate on an ExperimentSpec containing measurements, rules, and schema.
They return an AnomalyResult with the detected anomalies, cleaned dataset, and
execution metadata.

Usage
-----
    from solvers.base_solver import AnomalySolver
    from solvers.csp_solver import CSPSolver

    solver = CSPSolver(max_removals=50)
    result = solver.solve(experiment_spec)
"""

from abc import ABC, abstractmethod
from typing import Set, List

from domain.models import ExperimentSpec, AnomalyResult
from rules.engine import RuleEngine

class AnomalySolver(ABC):
    """
    Abstract interface for anomaly detection solvers.

    All solvers must implement the `solve` method, which takes an
    experiment specification and returns a result containing the
    indices of anomalies, the cleaned dataset, and other metadata.
    """
    def __init__(self):
        self.engine = RuleEngine()

    @abstractmethod
    def solve(self, spec: ExperimentSpec, free_indices: List[int] = []) -> AnomalyResult:
        """
        Find the minimal (or near‑minimal) set of anomalies.

        Parameters
        ----------
        spec : ExperimentSpec
            Complete experiment definition (measurements, rules, schema).

        Returns
        -------
        AnomalyResult
            Result containing anomalies, cleaned dataset, violations
            per rule, and solver‑specific metadata.

        Raises
        ------
        RuntimeError
            If the solver cannot find a feasible solution within its limits.
        """
        raise NotImplementedError
    
    def get_mandatory_removals(self, spec: ExperimentSpec) -> Set[int]:
        """
        Identify measurements that must be removed.

        A measurement is mandatory if it violates any individual HARD rule
        and that rule cannot be satisfied by removing other measurements
        (i.e., it is a single-point violation). Here we use a conservative
        heuristic: any measurement that violates at least one individual
        HARD rule is considered mandatory. This is safe (over-approximation)
        and speeds up the search.

        Returns
        -------
        Set[int]
            Indices (positions in spec.measurements list) that must be removed.
        """
        mandatory = set()
        for rule in spec.rules:
            if rule.severity.value == "hard" and rule.scope.value == "individual":
                violations = self.engine.evaluate(rule, spec.measurements)
                mandatory.update(violations)
        return mandatory