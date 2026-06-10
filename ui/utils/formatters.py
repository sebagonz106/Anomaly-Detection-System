"""
Pure functions that convert backend domain objects into display-ready
Python primitives (strings, dicts, DataFrames, HTML snippets). 

No Gradio imports.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pandas as pd

from src.domain.models import Measurement, Rule


# ----------------------------------------------------------------------
# HTML metric cards
# ----------------------------------------------------------------------

def color_for_value(value: float, thresholds: tuple = (0.8, 0.5)) -> str:
    """
    Return a CSS class name based on the value against thresholds.

    Return values:
        ≥ thresholds[0]  -> good
        ≥ thresholds[1]  -> warn
        <  thresholds[1]  -> bad
    """
    if value >= thresholds[0]:
        return "good"
    if value >= thresholds[1]:
        return "warn"
    return "bad"


def pipeline_result_to_metrics_html(eval_metrics: Optional[Any]) -> str:
    """
    Convert an EvalMetrics dataclass into a 4-column HTML card row.

    Returns an HTML string with four .metric-card divs:
        Precision | Recall | F1 | Removed %

    Color-codes each value:
        ≥ 0.80  -> .good (green)
        ≥ 0.50  -> .warn (amber)
        <  0.50  -> .bad  (red)

    Returns a placeholder string when eval_metrics is None
    (user data without ground truth).
    """
    if eval_metrics is None:
        return (
            '<div class="metrics-row">'
            '<div class="metric-card">Precision<br><span class="na">N/A</span></div>'
            '<div class="metric-card">Recall<br><span class="na">N/A</span></div>'
            '<div class="metric-card">F1 Score<br><span class="na">N/A</span></div>'
            '<div class="metric-card">Removed<br><span class="na">N/A</span></div>'
            '</div>'
        )

    precision = eval_metrics.precision
    recall = eval_metrics.recall
    f1 = eval_metrics.f1
    removed = eval_metrics.min_removal_pct

    def _card(label: str, value: float, fmt: str = ".3f") -> str:
        if value is None:
            val_str = "N/A"
            cls = "na"
        else:
            val_str = f"{value:{fmt}}"
            cls = color_for_value(value)
        return f'<div class="metric-card">{label}<br><span class="{cls}">{val_str}</span></div>'

    cards = (
        _card("Precision", precision),
        _card("Recall", recall),
        _card("F1 Score", f1),
        _card("Removed %", removed, ".1f"),
    )
    return f'<div class="metrics-row">{"".join(cards)}</div>'


# ----------------------------------------------------------------------
# Anomaly table DataFrame
# ----------------------------------------------------------------------

def _truncated_fields_str(fields: dict[str, Any], truncate: int = 5) -> str:
    """Return a JSON string of the measurement's fields, truncated to `truncate` keys."""
    if len(fields) > 5:
        preview = dict(list(fields.items())[:5])
        preview["..."] = f"+ {len(fields)-5} more"
    else:
        preview = fields
    return json.dumps(preview, indent=None, ensure_ascii=False)


def anomalies_to_dataframe(
    anomaly_indices: List[int],
    measurements: List[Measurement],
    explanations: Dict[int, str],
    violations_per_rule: Dict[str, List[int]],
    truncate_field_keys: Optional[int] = None
) -> pd.DataFrame:
    """
    Build a DataFrame with one row per detected anomaly.

    Columns:
        index        | int    | measurement index
        fields       | str    | JSON-formatted field snapshot (truncated)
        rules_hit    | str    | comma-separated rule IDs that flagged this index
        explanation  | str    | LLM explanation (or 'N/A')
    """
    if not anomaly_indices:
        return pd.DataFrame(columns=["index", "fields", "rules_hit", "explanation"])

    # Build a reverse mapping: measurement_index -> list of rule IDs
    rule_id_by_index: Dict[int, List[str]] = {}
    for rule_id, indices in violations_per_rule.items():
        for idx in indices:
            rule_id_by_index.setdefault(idx, []).append(rule_id)

    # Map measurement index to Measurement object
    meas_by_index = {m.index: m for m in measurements}

    rows = []
    for idx in anomaly_indices:
        meas = meas_by_index.get(idx)
        if meas is None:
            # Fallback: create a minimal placeholder
            fields_str = "{}"
        else:
            fields_str = _truncated_fields_str(meas.fields, 
                                               truncate=truncate_field_keys or len(meas.fields)
                                               )
        rules = rule_id_by_index.get(idx, [])
        rules_str = ", ".join(rules) if rules else ""

        explanation = explanations.get(idx, "N/A")

        rows.append({
            "index": idx,
            "fields": fields_str,
            "rules_hit": rules_str,
            "explanation": explanation,
        })

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Violations summary DataFrame
# ----------------------------------------------------------------------

def violations_to_dataframe(
    violations_per_rule: Dict[str, List[int]],
    rules: List[Rule],
) -> pd.DataFrame:
    """
    Build a summary DataFrame of rule violations.

    Columns:
        rule_id      | str   | rule identifier
        description  | str   | human-readable rule description
        severity     | str   | 'hard' or 'soft'
        scope        | str   | 'individual', 'global', 'group'
        n_violations | int   | count of violating indices
        indices      | str   | comma-separated violating indices (truncated at 20)

    Rows are sorted: hard rules first, then by descending n_violations.
    """
    if not rules:
        return pd.DataFrame(columns=["rule_id", "description", "severity", "scope", "n_violations", "indices"])

    # Build a lookup for rule metadata
    rule_by_id = {r.id: r for r in rules}

    rows = []
    for rule_id, indices in violations_per_rule.items():
        rule = rule_by_id.get(rule_id)
        if rule is None:
            continue

        n_violations = len(indices)
        # Truncate indices list to first 20
        if n_violations > 20:
            indices_str = ", ".join(str(i) for i in indices[:20]) + f" … (+{n_violations-20} more)"
        else:
            indices_str = ", ".join(str(i) for i in indices)

        rows.append({
            "rule_id": rule_id,
            "description": rule.description,
            "severity": rule.severity.value,
            "scope": rule.scope.value,
            "n_violations": n_violations,
            "indices": indices_str,
        })

    # Sort: hard first, then by n_violations descending
    severity_order = {"hard": 0, "soft": 1}
    df = pd.DataFrame(rows)
    if not df.empty:
        df["_sev_order"] = df["severity"].map(severity_order)
        df = df.sort_values(["_sev_order", "n_violations"], ascending=[True, False])
        df = df.drop(columns=["_sev_order"])
    return df


# ----------------------------------------------------------------------
# Measurements preview DataFrame
# ----------------------------------------------------------------------

def measurements_preview_dataframe(
    measurements: List[Measurement],
    max_rows: int = 50,
    anomaly_indices: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Convert the first max_rows measurements to a styled preview DataFrame.

    Each row is one measurement's .fields dict, plus:
        _index       | int   | measurement.index
        _anomaly     | bool  | True if index in anomaly_indices

    If anomaly_indices is provided, anomalous rows carry a flag column
    that the caller can use for conditional formatting.
    """
    if not measurements:
        return pd.DataFrame()

    data = []
    anomaly_set = set(anomaly_indices or [])
    for m in measurements[:max_rows]:
        row = dict(m.fields)
        row["_index"] = m.index
        row["_anomaly"] = m.index in anomaly_set
        data.append(row)

    return pd.DataFrame(data)


# ----------------------------------------------------------------------
# Status line
# ----------------------------------------------------------------------

def result_to_status_line(
    n_anomalies: int,
    elapsed: float,
    solver_used: str,
    feasible: Optional[bool] = None,
) -> str:
    """
    Format a one-line solver summary for the status strip.

    Example:
        '✓  12 anomalies detected  |  Hybrid(CSP->SA)  |  3.41 s  |  Feasible'
    """
    status_parts = []
    if n_anomalies == 0:
        status_parts.append("✓  No anomalies detected")
    else:
        status_parts.append(f"✓  {n_anomalies} anomal{'ies' if n_anomalies > 1 else 'y'} detected")

    status_parts.append(solver_used)
    status_parts.append(f"{elapsed:.2f} s")

    if feasible is not None:
        if feasible:
            status_parts.append("Feasible")
        else:
            status_parts.append("Not feasible")

    return "  |  ".join(status_parts)


# ----------------------------------------------------------------------
# Config flattening
# ----------------------------------------------------------------------

def config_dict_to_flat(config: dict) -> dict:
    """
    Flatten a nested config dict for display in the config tab.

    Example:
        {"llm": {"provider": "ollama", "params": {"model": "llama3.2"}}}
        -> {"llm.provider": "ollama", "llm.params.model": "llama3.2"}

    Used to populate individual gr.Textbox / gr.Number widgets.
    """
    flat = {}
    stack = [(config, "")]
    while stack:
        node, prefix = stack.pop()
        if not isinstance(node, dict):
            # If we encounter a non-dict value, store it under the current prefix.
            # This shouldn't happen if only passes dicts, but keep as a safety fallback:
            if prefix:
                flat[prefix] = node
            continue
        for key, value in node.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                stack.append((value, full_key))
            else:
                flat[full_key] = value
    return flat


# ----------------------------------------------------------------------
# Benchmark summary HTML table
# ----------------------------------------------------------------------

def benchmark_df_to_summary_html(summary_df: pd.DataFrame) -> str:
    """
    Convert the benchmark summary DataFrame to an HTML table with
    conditional coloring (F1 green/amber/red) for display in the
    benchmark tab's results panel.
    """
    if summary_df.empty:
        return "<p>No benchmark data available.</p>"

    # Ensure the required columns exist
    cols = ["solver", "exp_type", "f1", "precision", "recall", "time_seconds", "feasible"]
    missing = [c for c in cols if c not in summary_df.columns]
    if missing:
        # If critical columns are missing, fallback to a generic table
        return summary_df.to_html(index=False)

    # Build the table rows
    rows = []
    for _, row in summary_df.iterrows():
        f1_val = row["f1"]
        cls = color_for_value(f1_val)
        feasible = row.get("feasible", 0)
        feasible_str = "✓" if feasible > 0.5 else "✗"

        rows.append(f"""
        <tr>
            <td>{row["solver"]}</td>
            <td>{row["exp_type"]}</td>
            <td class="{cls}">{f1_val:.4f}</td>
            <td>{row["precision"]:.4f}</td>
            <td>{row["recall"]:.4f}</td>
            <td>{row["time_seconds"]:.3f}</td>
            <td>{feasible_str}</td>
        </tr>
        """)

    table = f"""
    <table class="benchmark-table">
        <thead>
            <tr>
                <th>Solver</th>
                <th>Type</th>
                <th>F1</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>Time (s)</th>
                <th>Feasible</th>
            </tr>
        </thead>
        <tbody>
            {''.join(rows)}
        </tbody>
    </table>
    """
    return table