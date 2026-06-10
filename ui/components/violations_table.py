"""
violations_table.py
-------------------
Helpers for rendering rule violations in the results panel.

Public API:
    build_violations_df(violations_per_rule, rules) -> pd.DataFrame
    build_anomaly_df(anomaly_indices, measurements,
                     violations_per_rule, explanations) -> pd.DataFrame
"""
import json
import pandas as pd
from typing import Dict, List, Any

from src.domain.models import Measurement, Rule


def build_violations_df(
    violations_per_rule: Dict[str, List[int]],
    rules: List[Rule],
) -> pd.DataFrame:
    """
    Return a DataFrame with one row per rule.

    Columns: rule_id | description | severity | scope | n_violations | sample_indices

    Rows where n_violations == 0 are included but shown last (sorted desc
    by n_violations, then by severity hard-first).

    An empty DataFrame (columns only) is returned when rules is empty.
    """
    if not rules:
        return pd.DataFrame(columns=[
            "rule_id", "description", "severity", "scope", "n_violations", "sample_indices"
        ])

    rows = []
    for rule in rules:
        rule_id = rule.id
        indices = violations_per_rule.get(rule_id, [])
        n_violations = len(indices)
        severity = rule.severity.value
        scope = rule.scope.value
        description = rule.description

        # Sample indices: show first 5, with ellipsis if more
        if n_violations == 0:
            sample = ""
        elif n_violations <= 5:
            sample = ", ".join(str(i) for i in indices)
        else:
            sample = ", ".join(str(i) for i in indices[:5]) + f" … (+{n_violations-5} more)"

        rows.append({
            "rule_id": rule_id,
            "description": description,
            "severity": severity,
            "scope": scope,
            "n_violations": n_violations,
            "sample_indices": sample,
        })

    df = pd.DataFrame(rows)

    # Sort: hard first, then by n_violations descending
    severity_order = {"hard": 0, "soft": 1}
    df["_sev_order"] = df["severity"].map(severity_order)
    df = df.sort_values(["_sev_order", "n_violations"], ascending=[True, False])
    df = df.drop(columns=["_sev_order"])

    return df


def _truncate_json(obj: dict, max_len: int = 80) -> str:
    """
    Convert a dict to a JSON string, truncating if it exceeds max_len.
    """
    text = json.dumps(obj, ensure_ascii=False)
    if len(text) > max_len:
        text = text[:max_len] + "…"
    return text


def build_anomaly_df(
    anomaly_indices: List[int],
    measurements: List[Measurement],
    violations_per_rule: Dict[str, List[int]],
    explanations: Dict[int, str],
    max_field_preview: int = 80,
) -> pd.DataFrame:
    """
    Return a DataFrame with one row per detected anomaly.

    Columns: index | rules_hit | explanation | fields_preview

    fields_preview is a JSON-truncated snapshot of the measurement's
    field dict (up to max_field_preview characters).

    An empty DataFrame (columns only) is returned when anomaly_indices is empty.
    """
    columns = ["index", "rules_hit", "explanation", "fields_preview"]
    if not anomaly_indices:
        return pd.DataFrame(columns=columns)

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
        if meas is not None:
            preview = _truncate_json(meas.fields, max_field_preview)
        else:
            preview = "{}"

        rules_hit = ", ".join(rule_id_by_index.get(idx, []))
        explanation = explanations.get(idx, "N/A")

        rows.append({
            "index": idx,
            "rules_hit": rules_hit,
            "explanation": explanation,
            "fields_preview": preview,
        })

    return pd.DataFrame(rows)