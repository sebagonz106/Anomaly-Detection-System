"""
metrics_card.py
---------------
Generates styled HTML metric cards for the results panel.

Public API:
    build_metrics_html(eval_metrics) -> str
    build_solver_info_html(result)   -> str
"""

from ui.utils.formatters import color_for_value


def build_metrics_html(eval_metrics) -> str:
    """
    Return an HTML row of four metric cards.

    When eval_metrics is None (no ground truth), returns an
    info message explaining that metrics require ground truth.

    Card layout (horizontal):
        ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
        │Precision │ │ Recall   │ │    F1    │ │ Removed% │
        │  0.921   │ │  0.875   │ │  0.897   │ │   8.3%   │
        └──────────┘ └──────────┘ └──────────┘ └──────────┘

    Uses CSS classes from APP_CSS (.metric-card, .metric-label, .metric-value).
    """
    if eval_metrics is None:
        return (
            '<p class="status-info" style="padding:16px;">'
            'Metrics not available — no ground truth provided for this run.</p>'
        )

    def card(label: str, value: str, cls: str = "") -> str:
        return (
            f'<div class="metric-card">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value {cls}">{value}</div>'
            f'</div>'
        )

    p = eval_metrics.precision
    r = eval_metrics.recall
    f1 = eval_metrics.f1
    rm = eval_metrics.min_removal_pct

    cards = "".join([
        card("Precision",  f"{p:.3f}",     color_for_value(p)),
        card("Recall",     f"{r:.3f}",     color_for_value(r)),
        card("F1 Score",   f"{f1:.3f}",    color_for_value(f1)),
        card("Removed",    f"{rm:.1f}%"),
        card("Feasible",
             "✓ Yes" if eval_metrics.feasible else "✗ No",
             "good" if eval_metrics.feasible else "bad"),
    ])
    return f'<div style="display:flex; gap:12px; flex-wrap:wrap;">{cards}</div>'


def build_solver_info_html(anomaly_result) -> str:
    """
    Return a concise solver status line as HTML.

    Example output:
        Solver: Hybrid(CSP->SA, lower_bound=3, restarts=1)
        Iterations: 14,823  |  Elapsed: 3.41 s

    Parameters
    ----------
    anomaly_result : AnomalyResult
        The solver result object containing solver_used, iterations, elapsed_seconds.

    Returns
    -------
    str
        HTML string with solver details.
    """
    if anomaly_result is None:
        return "<p class='status-info'>No solver information available.</p>"

    solver = anomaly_result.solver_used or "Unknown"
    iterations = anomaly_result.iterations
    elapsed = anomaly_result.elapsed_seconds

    # Format elapsed time: if >= 60, show minutes and seconds, else seconds.
    if elapsed >= 60:
        minutes = int(elapsed // 60)
        seconds = elapsed % 60
        elapsed_str = f"{minutes}m {seconds:.1f}s"
    else:
        elapsed_str = f"{elapsed:.2f}s"

    # Format iterations with thousands separator
    iter_str = f"{iterations:,}" if iterations is not None else "N/A"

    return (
        f'<div style="display:flex; flex-wrap:wrap; gap:16px; align-items:baseline; font-size:0.95rem; padding:4px 0;">'
        f'  <span><strong>Solver:</strong> {solver}</span>'
        f'  <span><strong>Iterations:</strong> {iter_str}</span>'
        f'  <span><strong>Elapsed:</strong> {elapsed_str}</span>'
        f'</div>'
    )