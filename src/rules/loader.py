"""
JSON to Rule object deserializer.

This module converts the JSON array produced by the LLM rule extraction
step into a list of domain.models.Rule objects.

The loader handles missing optional fields, type conversion, and
enum mapping. It is designed to be robust against minor variations
in the JSON structure.

Usage
-----
    from rules.loader import load_rules
    rules_json = llm_response  # list of dicts from the LLM
    rules = load_rules(rules_json)
"""

from __future__ import annotations

from typing import Any

from domain.models import Rule, RuleType, Severity, RuleScope


def load_rules(rules_json: list[dict]) -> list[Rule]:
    """
    Convert a list of JSON rule objects into Rule instances.

    Parameters
    ----------
    rules_json : list[dict]
        List of rule dictionaries, typically returned by the LLM.

    Returns
    -------
    list[Rule]
        Fully constructed Rule objects with validated enums and defaults.

    Example
    -------
    >>> rules_json = [
    ...     {
    ...         "id": "R1",
    ...         "rule_type": "range",
    ...         "fields": ["mz"],
    ...         "params": {"min": 100, "max": 1000},
    ...         "description": "m/z must be in [100, 1000]",
    ...         "severity": "hard",
    ...         "scope": "individual",
    ...         "weight": 1.0
    ...     }
    ... ]
    >>> rules = load_rules(rules_json)
    """
    result: list[Rule] = []

    for r in rules_json:
        # Required fields
        rule_id = r["id"]
        rule_type = RuleType(r["rule_type"])
        fields = r.get("fields", [])
        params = r.get("params", {})
        description = r.get("description", "")

        # Optional with defaults
        severity_str = r.get("severity", "hard")
        severity = Severity(severity_str)

        scope_str = r.get("scope", "individual")
        scope = RuleScope(scope_str)

        group_by = r.get("group_by")
        weight = float(r.get("weight", 1.0))

        result.append(
            Rule(
                id=rule_id,
                rule_type=rule_type,
                fields=fields,
                params=params,
                description=description,
                severity=severity,
                scope=scope,
                group_by=group_by,
                weight=weight,
            )
        )

    return result