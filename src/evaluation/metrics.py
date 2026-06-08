"""
Evaluation metrics for anomaly detection benchmarking.

This module provides a dataclass to store performance metrics and a
function to compute them from detected anomalies and ground truth.

Metrics include:
    - Precision, Recall, F1 score
    - Percentage of measurements removed
    - Execution time and iterations
    - Feasibility (whether all HARD rules are satisfied)
"""

from dataclasses import dataclass
from typing import List, Set


@dataclass
class EvalMetrics:
    """
    Container for evaluation metrics.

    Attributes
    ----------
    precision : float
        TP / (TP + FP). Rounded to 4 decimal places.
    recall : float
        TP / (TP + FN). Rounded to 4 decimal places.
    f1 : float
        Harmonic mean of precision and recall. Rounded to 4 decimals.
    min_removal_pct : float
        Percentage of measurements removed (len(anomalies_detected) / n_total * 100).
    elapsed_seconds : float
        Wall-clock execution time of the solver.
    iterations : int
        Number of iterations performed by the solver.
    feasible : bool
        Whether the cleaned dataset satisfies all HARD rules.
    """
    precision: float
    recall: float
    f1: float
    min_removal_pct: float
    elapsed_seconds: float
    iterations: int
    feasible: bool


def compute_metrics(
    anomalies_detected: List[int],
    ground_truth: List[int],
    n_total: int,
    elapsed_seconds: float,
    iterations: int,
    feasible: bool,
) -> EvalMetrics:
    """
    Compute evaluation metrics from detected anomalies and ground truth.

    Parameters
    ----------
    anomalies_detected : list[int]
        Indices flagged as anomalous by the solver.
    ground_truth : list[int]
        True anomaly indices (provided by the synthetic generator).
    n_total : int
        Total number of measurements in the original dataset.
    elapsed_seconds : float
        Execution time of the solver (in seconds).
    iterations : int
        Number of iterations performed by the solver.
    feasible : bool
        True if the cleaned dataset violates no HARD rules.

    Returns
    -------
    EvalMetrics
        Computed metrics, rounded appropriately.
    """
    gt = set(ground_truth)
    det = set(anomalies_detected)

    tp = len(gt & det)
    fp = len(det - gt)
    fn = len(gt - det)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return EvalMetrics(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        min_removal_pct=round(len(det) / n_total * 100, 2),
        elapsed_seconds=round(elapsed_seconds, 4),
        iterations=iterations,
        feasible=feasible,
    )