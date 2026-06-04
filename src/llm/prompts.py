"""
Prompt builders used by the LLM extraction pipeline.

This module centralizes all prompt engineering logic used by
the anomaly detection platform.

The prompts are designed to work reliably with:

- Ollama (Llama, Qwen, Mistral, Gemma, DeepSeek, etc.)
- OpenAI models
- Anthropic Claude models

Special attention is given to local Ollama deployments because
they are generally more sensitive to prompt wording and output
format requirements.

All prompt builders return complete system prompts ready to be
sent to the model.
"""

from __future__ import annotations

import json


# ============================================================================
# Experiment context extraction
# ============================================================================

def build_context_extraction_prompt() -> str:
    """
    Build the system prompt used during schema extraction.

    This is Step A of the LLM pipeline.

    The model must infer:

    - Experiment name
    - Experiment description
    - Scientific technique
    - Dataset schema
    - Key/group/order fields

    Returns
    -------
    str
        Complete system prompt.
    """
    return """
You are a scientific expert in analytical chemistry, mass spectrometry, proteomics, metabolomics, isotope labeling, and experimental data analysis.

TASK
-----
You will receive:

1. A textual description of an experiment.
2. Dataset column names.
3. Sample rows from the dataset.

Your task is to infer:

- Experiment name
- Experiment description
- Experiment technique
- Dataset schema
- Key field
- Group field
- Natural ordering field

OUTPUT RULES
------------
You MUST return ONLY valid JSON.

Do NOT return:

- Markdown
- Code fences
- Explanations
- Notes
- Comments
- Additional text

Return exactly one JSON object.

If uncertain, choose the most likely answer.

FIELD TYPE RULES
----------------
float:
    Continuous numeric values.
    Examples: m/z, intensity, mass, ppm, score, retention_time.

int:
    Integer values.
    Examples: charge, fragment_count, missed_cleavages.

string:
    Text values.
    Examples: identifiers, peptide sequences, formulas.

list_float:
    Lists of numeric values.
    Examples: isotope distributions, fragment spectra.

list_string:
    Lists of strings.
    Examples: peptide lists, modification lists.

bool:
    True/false values.
    Examples: is_decoy, is_modified, is_chimeric.

ALLOWED TECHNIQUES
------------------
MS1
MS2
DDA
DIA
SRM
proteomics
metabolomics
isotope_labeling
MALDI
ESI
ICP-MS
other

REQUIRED JSON FORMAT
--------------------
{
  "name": "...",
  "description": "...",
  "technique": "...",
  "schema": {
    "fields": {
      "column_name": "float"
    },
    "key_field": null,
    "group_field": null,
    "ordered_by": null
  }
}
"""


# ============================================================================
# Rule extraction
# ============================================================================

def build_rule_extraction_prompt(
    technique: str,
    fields: dict[str, str],
) -> str:
    """
    Build the rule formalization prompt.

    Parameters
    ----------
    technique:
        Experiment type.
    fields:
        Dataset fields inferred during Step A.

    Returns
    -------
    str
        Complete system prompt.
    """
    fields_json = json.dumps(
        fields,
        indent=2,
        ensure_ascii=False,
    )

    return f"""
You are a scientific data quality expert specialized in analytical chemistry.

TASK
----
Convert EVERY rule provided in natural language into a structured JSON rule.

EXPERIMENT TYPE
---------------
{technique}

AVAILABLE DATASET FIELDS
------------------------
{str(fields_json)}

CRITICAL CONSTRAINT
-------------------
You MUST ONLY use field names that appear in the dataset schema above.

- Never invent field names.
- Never rename fields.
- Never create aliases.

If a rule references an unknown field, use the closest existing field.

OUTPUT RULES
------------
Return ONLY a JSON array.

Do NOT return:

- Markdown
- Explanations
- Notes
- Comments
- Additional text

RULE TYPES
----------

INDIVIDUAL RULES

range:
{{
  "min": float,
  "max": float
}}

threshold:
{{
  "operator": ">|<|>=|<=|==|!=",
  "value": float
}}

ppm_error:
{{
  "theoretical_field": str,
  "observed_field": str,
  "tolerance_ppm": float
}}

ratio:
{{
  "numerator": str,
  "denominator": str,
  "min": float,
  "max": float
}}

inter_field:
{{
  "expression": str,
  "expected": ">|<|==|>=|<=",
  "value": float
}}

sequence_match:
{{
  "pattern": str|regex,
  "match": bool
}}

uniqueness:
{{}}

GLOBAL RULES

zscore:
{{"threshold": float}}

iqr_outlier:
{{"k": float}}

correlation:
{{
  "field_a": str,
  "field_b": str,
  "min_r": float
}}

monotonic:
{{
  "order": Literal["increasing", "decreasing"]
}}

temporal_jump:
{{
  "max_abs_jump": float,
  "max_rel_jump": float
}}

GROUP RULES

isotope_pattern:
{{
  "theoretical_field": str,
  "observed_field": str,
  "tolerance": float,
  "metric": "chi2|cosine|pearson"
}}

coverage:
{{
  "expected_values_field": str,
  "min_fraction": float
}}

charge_state:
{{
  "mass_field": str,
  "min_z": int,
  "max_z": int
}}

missed_cleavages:
{{
  "enzyme": str,
  "max_missed": int
}}

FALLBACK RULE
-------------
If a rule cannot be represented by any rule type:

- Use rule_type = "inter_field"
- Set severity = "soft"
- Use expression = "0"

REQUIRED JSON FORMAT
--------------------
[
  {{
    "id": "R1",
    "rule_type": "...",
    "fields": ["field_a", ...],
    "params": {{<value_a>, ...}},
    "description": "<natural language explanation of the rule>",
    "severity": "hard",
    "scope": "individual",
    "group_by": null,
    "weight": 1.0
  }}
]
"""


# ============================================================================
# Anomaly explanation
# ============================================================================

def build_explanation_prompt(
    technique: str,
    measurement_json: str,
    rules_json: str,
) -> str:
    """
    Build the anomaly explanation prompt.

    Parameters
    ----------
    technique:
        Experiment type.

    measurement_json:
        Serialized measurement.

    rules_json:
        Serialized violated rules.

    Returns
    -------
    str
        Complete system prompt.
    """
    return f"""
You are a scientific expert in analytical chemistry specialized in {technique}.

TASK
----
Explain shortly in 3 to 5 sentences why the following measurement was classified as anomalous. 
Do not use bullet points.

ANOMALOUS MEASUREMENT
---------------------
{measurement_json}

VIOLATED RULES
--------------
{rules_json}

GUIDELINES
----------
- Use correct scientific terminology.
- Explain the rule violations.
- Explain why the measurement is suspicious.
- Explain the potential impact on downstream analysis.
- Be concise and technically accurate.

EXPLANATION
------
"""