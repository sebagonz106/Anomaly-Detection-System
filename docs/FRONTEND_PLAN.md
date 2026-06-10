# FRONTEND_PLAN.md — Gradio GUI for the Anomaly Detection System

## 1. Overview

This document is the authoritative implementation blueprint for the Gradio-based
graphical user interface that wraps `src/main.py`'s `AnomalyDetectionBackend`.
Every file described here is listed with its exact purpose, the Gradio components
it uses, the backend methods it calls, and the callback signatures that wire them
together. A developer reading this document should be able to implement each file
without ambiguity.

### Design Principles (applied throughout)
- **Scientific instrument aesthetic** — dark sidebar + luminous data panels, monospace
  accent on numeric outputs, a teal/cyan primary accent (`#0EA5E9`) on a slate
  background. Every layout choice reflects that this is a precision analytics tool.
- **One source of truth** — `backend_bridge.py` holds the singleton backend; every
  tab imports from it, never instantiates its own.
- **Progressive disclosure** — simple mode first; advanced options behind accordions.
- **Fail gracefully** — every backend call is wrapped; errors surface as styled
  warning boxes, never as Python tracebacks.
- **State isolation** — each tab carries its own `gr.State` objects; nothing leaks
  across tabs except the shared backend instance.

---

## 2. Directory Structure

```
ui/                                  ← sibling to src/, at project root
│
├── __init__.py                       ← empty; marks ui as a package
├── app.py                            ← entry point: builds and launches the app
├── backend_bridge.py                 ← singleton backend + safe wrappers
│
├── tabs/
│   ├── __init__.py
│   ├── detection_tab.py              ← Tab 1 — run experiments, view results
│   ├── config_tab.py                 ← Tab 2 — edit and reload configuration
│   ├── benchmark_tab.py              ← Tab 3 — benchmark solvers, view plots
│   ├── generation_tab.py             ← Tab 4 — generate dataset, view results
│   ├── inspection_tab.py             ← Tab 5 — generate dataset, inspect violated rules
│   └── results_viewer_tab.py         ← Tab 6 — load previous experiment
│
├── components/
│   ├── __init__.py
│   ├── results_panel.py              ← reusable anomaly results layout
│   ├── metrics_card.py               ← P / R / F1 display helpers
│   └── violations_table.py           ← per-rule violations DataFrame layout
│
└── utils/
    ├── __init__.py
    ├── formatters.py                 ← convert domain objects → display strings/dicts
    └── constants.py                  ← palette, labels, shared choice lists
```

Place `ui/` at the project root:

```
project_root/
├── config.yaml
├── requirements.txt
├── src/
│   ├── main.py
│   ├── domain/
│   ├── llm/
│   ├── rules/
│   ├── solvers/
│   └── evaluation/
├── ui/               ← NEW
│   └── ...
├── results/
└── tests/
```

---

## 3. Technology Stack

| Concern | Choice | Notes |
|---|---|---|
| UI framework | `gradio >= 4.26` | Blocks API; `gr.Tabs`, `gr.State`, `gr.DataFrame` |
| Plotting | `matplotlib` | Returned as `gr.Plot` (figures) or `gr.Image` (PNG paths) |
| Tables | `pandas` + `gr.DataFrame` | All tabular data uses pd.DataFrame |
| State | `gr.State` | Per-tab; no global mutable dicts |
| Config I/O | `pyyaml` | Already a project dependency |
| Async | Synchronous callbacks | SA/Benchmark are long-running; use `gr.Progress` |
| Theming | `gr.themes.Base()` with custom CSS | Injected via `css=` param in `gr.Blocks` |

---

## 4. Tab Architecture

```
┌─────────────────────────────────────────────────────────┐
│  🔬  Anomaly Detection System                           │
├─────────────────────────────────────────────────────────┤
│  [  Detection  ]  [  Configuration  ]  [  Benchmark  ]  │
│                                                         │
│  Tab 1 — Detection                                      │
│  ┌─────────────────┬───────────────────────────────┐   │
│  │  Left panel     │  Right panel                  │   │
│  │  — Mode radio   │  — Status / log strip         │   │
│  │  — Mode A panel │  — Metrics cards              │   │
│  │    (built-in)   │  — Anomaly table              │   │
│  │  — Mode B panel │  — Violations accordion       │   │
│  │    (custom CSV) │  — Explanations accordion     │   │
│  │  — Run button   │  — Download result button     │   │
│  └─────────────────┴───────────────────────────────┘   │
│                                                         │
│  Tab 2 — Configuration                                  │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Accordion: LLM Provider                        │   │
│  │  Accordion: Solver Settings                     │   │
│  │    — SA params / CSP params / Hybrid params     │   │
│  │  Accordion: Generator Settings                  │   │
│  │  [Save to config.yaml]  [Reload from disk]      │   │
│  │  Status strip                                   │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  Tab 3 — Benchmark & Evaluation                         │
│  ┌─────────────────┬───────────────────────────────┐   │
│  │  Left panel     │  Right panel                  │   │
│  │  — Exp types    │  — Summary table              │   │
│  │  — Rates        │  — F1 heatmap image           │   │
│  │  — Options      │  — Time boxplot image         │   │
│  │  — Run button   │  — Convergence plots gallery  │   │
│  │                 │  — Raw CSV download           │   │
│  └─────────────────┴───────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 5. File-by-File Implementation

### 5.1 `ui/utils/constants.py`

**Purpose:** single source of all display labels, palette hex values, and
repeated choice lists. No logic — only data.

```python
# ── Palette ───────────────────────────────────────────────────────────────
PRIMARY      = "#0EA5E9"   # sky-blue accent (interactive elements)
SURFACE      = "#0F172A"   # slate-900 background
SURFACE_ALT  = "#1E293B"   # slate-800 panel backgrounds
TEXT_MAIN    = "#F1F5F9"   # slate-100 body text
TEXT_DIM     = "#94A3B8"   # slate-400 labels/captions
SUCCESS      = "#22C55E"   # green-500 (feasible / good metrics)
WARNING      = "#F59E0B"   # amber-500 (soft violations)
DANGER       = "#EF4444"   # red-500 (hard violations / errors)
MONO         = "JetBrains Mono, Menlo, monospace"

# ── Experiment types ───────────────────────────────────────────────────────
EXPERIMENT_TYPES = ["ms1", "dda", "proteomics", "isotope"]

EXPERIMENT_LABELS = {
    "ms1":        "MS1 — Survey Scan",
    "dda":        "DDA — Peptide Identification",
    "proteomics": "Proteomics — Label-Free Quantification",
    "isotope":    "Isotope Pattern Analysis",
}

# ── Solver names ───────────────────────────────────────────────────────────
SOLVER_OPTIONS = ["hybrid", "sa", "csp"]

# ── Anomaly rate presets ───────────────────────────────────────────────────
ANOMALY_RATE_PRESETS = [0.05, 0.10, 0.20, 0.30]

# ── LLM provider options ───────────────────────────────────────────────────
LLM_PROVIDERS = ["ollama", "anthropic", "openai"]

# ── Custom CSS injected into gr.Blocks ────────────────────────────────────
#   Overrides Gradio's default theme to match the dark scientific palette.
APP_CSS = """
/* Root tokens */
:root {
    --primary:     #0EA5E9;
    --surface:     #0F172A;
    --surface-alt: #1E293B;
    --text-main:   #F1F5F9;
    --text-dim:    #94A3B8;
    --success:     #22C55E;
    --warning:     #F59E0B;
    --danger:      #EF4444;
    --radius:      6px;
    --font-mono:   'JetBrains Mono', 'Menlo', monospace;
}

/* App shell */
body, .gradio-container { background: var(--surface) !important; }
.gr-box, .gr-panel { background: var(--surface-alt) !important;
                     border: 1px solid #334155 !important;
                     border-radius: var(--radius) !important; }

/* Tab headers */
.tab-nav button { color: var(--text-dim) !important;
                  font-weight: 500; letter-spacing: .03em; }
.tab-nav button.selected { color: var(--primary) !important;
                            border-bottom: 2px solid var(--primary) !important; }

/* Metric cards (injected HTML) */
.metric-card { background: #1E293B; border: 1px solid #334155;
               border-radius: 8px; padding: 16px 20px; text-align: center; }
.metric-label { color: #94A3B8; font-size: .75rem; text-transform: uppercase;
                letter-spacing: .08em; margin-bottom: 4px; }
.metric-value { color: #F1F5F9; font-size: 2rem; font-weight: 700;
                font-family: var(--font-mono); }
.metric-value.good  { color: #22C55E; }
.metric-value.warn  { color: #F59E0B; }
.metric-value.bad   { color: #EF4444; }

/* Anomaly badge */
.anomaly-badge { display: inline-block; background: #EF4444;
                 color: #fff; border-radius: 4px;
                 padding: 2px 8px; font-size: .8rem;
                 font-family: var(--font-mono); }

/* Status strip */
.status-ok   { color: #22C55E; font-weight: 600; }
.status-err  { color: #EF4444; font-weight: 600; }
.status-info { color: #94A3B8; }

/* Section headers */
.section-header { color: #0EA5E9; font-size: .7rem; font-weight: 700;
                  text-transform: uppercase; letter-spacing: .12em;
                  border-bottom: 1px solid #334155; padding-bottom: 6px;
                  margin-bottom: 12px; }

/* DataFrame override */
.gr-dataframe table { font-family: var(--font-mono); font-size: .8rem; }
"""
```

---

### 5.2 `ui/utils/formatters.py`

**Purpose:** Pure functions that convert backend domain objects into display-ready
Python primitives (strings, dicts, DataFrames, HTML snippets). No Gradio imports.

```python
from __future__ import annotations
from typing import Any, Dict, List, Optional
import pandas as pd


def pipeline_result_to_metrics_html(eval_metrics) -> str:
    """
    Convert an EvalMetrics dataclass into a 4-column HTML card row.

    Returns an HTML string with four .metric-card divs:
        Precision | Recall | F1 | Removed %

    Color-codes each value:
        ≥ 0.80  → .good (green)
        ≥ 0.50  → .warn (amber)
        < 0.50  → .bad  (red)

    Returns a placeholder string when eval_metrics is None
    (user data without ground truth).
    """
    ...


def anomalies_to_dataframe(
    anomaly_indices: List[int],
    measurements: List[Any],         # list[Measurement]
    explanations: Dict[int, str],
    violations_per_rule: Dict[str, List[int]],
) -> pd.DataFrame:
    """
    Build a DataFrame with one row per detected anomaly.

    Columns:
        index        | int    | measurement index
        fields       | str    | JSON-formatted field snapshot (truncated)
        rules_hit    | str    | comma-separated rule IDs that flagged this index
        explanation  | str    | LLM explanation (or 'N/A')

    Used to populate the anomaly table in the results panel.
    """
    ...


def violations_to_dataframe(
    violations_per_rule: Dict[str, List[int]],
    rules: List[Any],                # list[Rule]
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
    ...


def measurements_preview_dataframe(
    measurements: List[Any],         # list[Measurement]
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
    ...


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
    ...


def config_dict_to_flat(config: dict) -> dict:
    """
    Flatten a nested config dict for display in the config tab.

    Example:
        {"llm": {"provider": "ollama", "params": {"model": "llama3.2"}}}
        →  {"llm.provider": "ollama", "llm.params.model": "llama3.2"}

    Used to populate individual gr.Textbox / gr.Number widgets.
    """
    ...


def benchmark_df_to_summary_html(summary_df: pd.DataFrame) -> str:
    """
    Convert the benchmark summary DataFrame to an HTML table with
    conditional coloring (F1 green/amber/red) for display in the
    benchmark tab's results panel.
    """
    ...
```

---

### 5.3 `ui/backend_bridge.py`

**Purpose:** Import-path management plus a thread-safe singleton backend.
All tabs import `get_backend()` from here; they never call `create_backend()` directly.

```python
"""
backend_bridge.py
-----------------
Bootstraps sys.path so that src/ packages are importable from gui/,
then exposes a singleton AnomalyDetectionBackend through get_backend().

All public functions in this module are safe-wrappers: they catch
BackendError / LLMUnavailableError and return (None, error_message)
tuples so callers never need bare try/except blocks.
"""

from __future__ import annotations
import sys, threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── Path bootstrap ─────────────────────────────────────────────────────────
_GUI_DIR     = Path(__file__).parent
_PROJECT_ROOT = _GUI_DIR.parent
_SRC_DIR     = _PROJECT_ROOT / "src"

if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# ── Backend import (after path fix) ───────────────────────────────────────
from main import (
    AnomalyDetectionBackend,
    create_backend,
    PipelineResult,
    BenchmarkResult,
    LLMUnavailableError,
    BackendError,
    ExperimentNotFoundError,
    DataLoadError,
)

# ── Singleton ─────────────────────────────────────────────────────────────
_lock    : threading.Lock                       = threading.Lock()
_backend : Optional[AnomalyDetectionBackend]   = None

def get_backend() -> AnomalyDetectionBackend:
    """
    Return the singleton AnomalyDetectionBackend, creating it on first call.
    Thread-safe via _lock.
    """
    global _backend
    with _lock:
        if _backend is None:
            _backend = create_backend()
    return _backend


# ── Safe wrappers (return (result, error_str) tuples) ─────────────────────

def safe_run_basic_experiment(
    experiment_type: str,
    solver_name: str,
    n: int,
    anomaly_rate: float,
    seed: int,
    inject_global: bool,
    explain: bool,
) -> Tuple[Optional[PipelineResult], str]:
    """
    Wrapper for backend.run_basic_experiment().

    Returns (PipelineResult, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().run_basic_experiment(
            experiment_type=experiment_type,
            solver_name=solver_name,
            n=n,
            anomaly_rate=anomaly_rate,
            seed=seed,
            inject_global=inject_global,
            explain=explain,
        )
        return result, ""
    except LLMUnavailableError as e:
        return None, f"LLM unavailable: {e}"
    except ExperimentNotFoundError as e:
        return None, f"Experiment not found: {e}"
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_run_full_pipeline(
    description: str,
    rules_text: str,
    csv_path: Optional[str],
    experiment_type: Optional[str],
    solver_name: str,
    n: int,
    anomaly_rate: float,
    seed: int,
    inject_global: bool,
    explain: bool,
) -> Tuple[Optional[PipelineResult], str]:
    """
    Wrapper for backend.run_full_pipeline().

    Returns (PipelineResult, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().run_full_pipeline(
            description=description,
            rules_text=rules_text,
            csv_path=csv_path,
            experiment_type=experiment_type if experiment_type else None,
            solver_name=solver_name,
            n=n,
            anomaly_rate=anomaly_rate,
            seed=seed,
            inject_global=inject_global,
            explain=explain,
        )
        return result, ""
    except LLMUnavailableError as e:
        return None, f"LLM unavailable — check your provider config: {e}"
    except ValueError as e:
        return None, f"Invalid input: {e}"
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_run_benchmark(
    experiment_types: List[str],
    anomaly_rates: List[float],
    inject_global: bool,
    include_csp: bool,
    small_threshold: int,
    max_csp_removals: int,
) -> Tuple[Optional[BenchmarkResult], str]:
    """
    Wrapper for backend.run_benchmark().

    Returns (BenchmarkResult, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().run_benchmark(
            experiment_types=experiment_types,
            anomaly_rates=anomaly_rates,
            inject_global=inject_global,
            include_csp=include_csp,
            small_threshold=small_threshold,
            max_csp_removals=max_csp_removals,
            save_csv=True,
            generate_plots=True,
        )
        return result, ""
    except BackendError as e:
        return None, f"Benchmark error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_update_config(updates: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Wrapper for backend.update_config().

    Returns (True, "") on success, (False, error_message) on failure.
    """
    try:
        get_backend().update_config(updates, save_to_disk=True)
        return True, "Configuration saved."
    except Exception as e:
        return False, f"Could not save config: {e}"


def safe_reload_config() -> Tuple[Optional[Dict], str]:
    """
    Wrapper for backend.reload_config().

    Returns (config_dict, "") on success, (None, error_message) on failure.
    """
    try:
        cfg = get_backend().reload_config()
        return cfg, "Configuration reloaded from disk."
    except Exception as e:
        return None, f"Could not reload config: {e}"


def safe_save_results(pipeline_result: PipelineResult) -> Tuple[Optional[str], str]:
    """
    Wrapper for backend.save_results().

    Returns (file_path_str, "") on success, (None, error_message) on failure.
    """
    try:
        path = get_backend().save_results(pipeline_result)
        return str(path), f"Results saved to {path}"
    except Exception as e:
        return None, f"Could not save results: {e}"
```

---

### 5.4 `ui/components/metrics_card.py`

**Purpose:** Build the HTML string for the four-metric card row.
No Gradio components — returns raw HTML for injection into `gr.HTML`.

```python
"""
metrics_card.py
---------------
Generates styled HTML metric cards for the results panel.

Public API:
    build_metrics_html(eval_metrics) -> str
    build_solver_info_html(result)   -> str
"""

def _color_class(value: float) -> str:
    """Map a 0–1 score to a CSS class: 'good', 'warn', or 'bad'."""
    if value >= 0.80: return "good"
    if value >= 0.50: return "warn"
    return "bad"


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

    p  = eval_metrics.precision
    r  = eval_metrics.recall
    f1 = eval_metrics.f1
    rm = eval_metrics.min_removal_pct

    cards = "".join([
        card("Precision",  f"{p:.3f}",     _color_class(p)),
        card("Recall",     f"{r:.3f}",     _color_class(r)),
        card("F1 Score",   f"{f1:.3f}",    _color_class(f1)),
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
    """
    ...
```

---

### 5.5 `ui/components/violations_table.py`

**Purpose:** Build the violations DataFrame for `gr.DataFrame`.

```python
"""
violations_table.py
-------------------
Helpers for rendering rule violations in the results panel.

Public API:
    build_violations_df(violations_per_rule, rules) -> pd.DataFrame
    build_anomaly_df(anomaly_indices, measurements,
                     violations_per_rule, explanations) -> pd.DataFrame
"""
import pandas as pd
from typing import Dict, List, Any


def build_violations_df(
    violations_per_rule: Dict[str, List[int]],
    rules: List[Any],
) -> pd.DataFrame:
    """
    Return a DataFrame with one row per rule.

    Columns: rule_id | description | severity | scope | n_violations | sample_indices

    Rows where n_violations == 0 are included but shown last (sorted desc
    by n_violations, then by severity hard-first).

    An empty DataFrame (columns only) is returned when rules is empty.
    """
    ...


def build_anomaly_df(
    anomaly_indices: List[int],
    measurements: List[Any],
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
    ...
```

---

### 5.6 `ui/components/results_panel.py`

**Purpose:** Build the reusable right-panel layout for detection results.
Returns a dict of `gr.Component` references so the parent tab can wire them
into its callbacks.

```python
"""
results_panel.py
----------------
Declares the Gradio layout for the detection results right panel.
Must be called inside an active gr.Blocks context.

Usage (inside detection_tab.py):
    with gr.Column():
        rp = build_results_panel()
    # rp["status_html"], rp["metrics_html"], rp["anomaly_df"],
    # rp["violations_df"], rp["explanations_html"], rp["download_btn"]
"""
import gradio as gr


def build_results_panel() -> dict:
    """
    Lay out the results right panel and return component references.

    Layout:
        [Status strip — HTML]
        [Metrics row — HTML]
        [Data Preview accordion]
            gr.DataFrame  (measurements, with anomaly flag column)
        [Anomalies accordion — open by default]
            gr.DataFrame  (anomaly_index | rules_hit | explanation | fields)
        [Rule Violations accordion]
            gr.DataFrame  (rule_id | description | severity | n_violations)
        [Explanations accordion]
            gr.HTML       (scrollable, one block per anomaly)
        [Download JSON button]
        [gr.File — hidden, populated on download]

    Returns:
        {
          "status_html":        gr.HTML,
          "metrics_html":       gr.HTML,
          "data_preview_df":    gr.DataFrame,
          "anomaly_df":         gr.DataFrame,
          "violations_df":      gr.DataFrame,
          "explanations_html":  gr.HTML,
          "download_btn":       gr.Button,
          "download_file":      gr.File,
        }
    """
    status_html = gr.HTML(
        '<p class="status-info">Run an experiment to see results.</p>',
        label="Status",
    )

    metrics_html = gr.HTML(
        '<p class="status-info">No metrics yet.</p>',
        label="Performance Metrics",
    )

    with gr.Accordion("📋 Data Preview", open=False):
        data_preview_df = gr.DataFrame(
            label="Measurements (first 50 rows; anomalies flagged)",
            interactive=False,
            wrap=False,
        )

    with gr.Accordion("🚨 Detected Anomalies", open=True):
        anomaly_df = gr.DataFrame(
            label="Anomaly details",
            interactive=False,
            wrap=True,
        )

    with gr.Accordion("📏 Rule Violations", open=False):
        violations_df = gr.DataFrame(
            label="Violations per rule (clean dataset)",
            interactive=False,
            wrap=False,
        )

    with gr.Accordion("💬 LLM Explanations", open=False):
        explanations_html = gr.HTML(
            '<p class="status-info">LLM explanations appear here after detection.</p>'
        )

    with gr.Row():
        download_btn  = gr.Button("⬇  Save Results to JSON", variant="secondary")
        download_file = gr.File(visible=False, label="result.json")

    return {
        "status_html":       status_html,
        "metrics_html":      metrics_html,
        "data_preview_df":   data_preview_df,
        "anomaly_df":        anomaly_df,
        "violations_df":     violations_df,
        "explanations_html": explanations_html,
        "download_btn":      download_btn,
        "download_file":     download_file,
    }
```

---

### 5.7 `ui/tabs/detection_tab.py`

**Purpose:** Implement Tab 1 — Detection. Handles both built-in template mode
(use cases 1, 2, 3, 5) and custom CSV + LLM mode (use cases 4, 6, 8, 10, 13).

```python
"""
detection_tab.py
----------------
Tab 1: Experiment Detection

Two modes selectable via a radio button:
    A. Built-in Experiment — uses pre-defined templates, no LLM required.
       Calls: run_basic_experiment()
    B. Custom Data (LLM Pipeline) — user supplies CSV + description + rules.
       Calls: run_full_pipeline()

Both modes share the same results panel (right column).
The current PipelineResult is stored in a gr.State so the download
button can reference it without re-running the experiment.
"""

import gradio as gr
import pandas as pd
from typing import Optional

from ui.backend_bridge import (
    get_backend,
    safe_run_basic_experiment,
    safe_run_full_pipeline,
    safe_save_results,
)
from ui.components.results_panel import build_results_panel
from ui.components.metrics_card import build_metrics_html, build_solver_info_html
from ui.components.violations_table import build_violations_df, build_anomaly_df
from ui.utils.formatters import (
    measurements_preview_dataframe,
    result_to_status_line,
)
from ui.utils.constants import EXPERIMENT_TYPES, EXPERIMENT_LABELS, SOLVER_OPTIONS


def _build_explanations_html(explanations: dict) -> str:
    """
    Render each anomaly explanation as a collapsible card.

    Returns an empty message when explanations is empty or None.
    Each card shows the anomaly index as a header and the explanation text as body.
    Uses inline styles compatible with APP_CSS.
    """
    if not explanations:
        return '<p class="status-info">No explanations generated (LLM not used or no anomalies).</p>'

    cards = []
    for idx, text in sorted(explanations.items()):
        cards.append(
            f'<div style="border:1px solid #334155; border-radius:6px; '
            f'padding:12px 16px; margin-bottom:10px;">'
            f'<div style="color:#0EA5E9; font-size:.75rem; font-weight:700; '
            f'text-transform:uppercase; letter-spacing:.08em; margin-bottom:6px;">'
            f'Anomaly #{idx}</div>'
            f'<div style="color:#CBD5E1; line-height:1.6;">{text}</div>'
            f'</div>'
        )
    return "\n".join(cards)


def build_detection_tab() -> None:
    """
    Build and wire Tab 1 inside the active gr.Blocks context.

    Layout:
        gr.Row
          Left column (controls):
            mode_radio              — Built-in | Custom Data
            builtin_panel (group):
              exp_type_dropdown
              n_slider
              anomaly_rate_slider
              seed_number
              inject_global_check
              solver_dropdown
              explain_check
            custom_panel (group):
              csv_file_upload
              experiment_type_for_gen  (optional, for synthetic data)
              description_text
              rules_text
              solver_dropdown_custom
              explain_check_custom
              advanced_accordion:
                n_slider_custom
                anomaly_rate_slider_custom
                seed_number_custom
                inject_global_check_custom
            run_button
            status_strip (small gr.HTML below button)

          Right column (results):
            [results panel from build_results_panel()]

    State:
        pipeline_state : gr.State(None)  — holds the last PipelineResult
    """

    pipeline_state = gr.State(None)  # persists the last PipelineResult

    with gr.Row(equal_height=False):

        # ── LEFT PANEL: Controls ─────────────────────────────────────────
        with gr.Column(scale=1, min_width=320):

            gr.HTML('<div class="section-header">⚗ Detection Mode</div>')

            mode_radio = gr.Radio(
                choices=["Built-in Experiment", "Custom Data (LLM Pipeline)"],
                value="Built-in Experiment",
                label="Mode",
                info="Built-in uses template rules without LLM. "
                     "Custom Data requires a configured LLM provider.",
            )

            # ── MODE A: Built-in ─────────────────────────────────────────
            with gr.Group(visible=True) as builtin_panel:
                gr.HTML('<div class="section-header">Built-in Template</div>')

                exp_type_dropdown = gr.Dropdown(
                    choices=[
                        (EXPERIMENT_LABELS[t], t) for t in EXPERIMENT_TYPES
                    ],
                    value="ms1",
                    label="Experiment Type",
                )

                template_info = gr.HTML("")  # shows rule count + description
                # Updated when exp_type_dropdown changes (callback A1)

                with gr.Row():
                    n_slider = gr.Slider(
                        minimum=50, maximum=500, step=10, value=150,
                        label="Dataset Size (n)",
                    )
                    anomaly_rate_slider = gr.Slider(
                        minimum=0.01, maximum=0.99, step=0.01, value=0.10,
                        label="Anomaly Rate",
                    )

                with gr.Row():
                    seed_number = gr.Number(value=42, label="Random Seed", precision=0)
                    inject_global_check = gr.Checkbox(
                        value=False, label="Inject Global Anomalies"
                    )

                with gr.Row():
                    solver_dropdown = gr.Dropdown(
                        choices=SOLVER_OPTIONS, value="hybrid", label="Solver"
                    )
                    explain_check = gr.Checkbox(
                        value=False,
                        label="LLM Explanations",
                        info="Requires a configured LLM provider",
                    )

            # ── MODE B: Custom Data (LLM Pipeline) ───────────────────────
            with gr.Group(visible=False) as custom_panel:
                gr.HTML('<div class="section-header">Custom Data</div>')

                csv_file_upload = gr.File(
                    label="Upload CSV Dataset",
                    file_types=[".csv"],
                )

                gr.Markdown(
                    "**— or generate synthetic data —**",
                    visible=True,
                )
                experiment_type_gen = gr.Dropdown(
                    choices=[(EXPERIMENT_LABELS[t], t) for t in EXPERIMENT_TYPES],
                    value=None,
                    label="Generate Synthetic Data (optional, overrides CSV)",
                    allow_custom_value=False,
                )

                description_text = gr.Textbox(
                    label="Experiment Description",
                    placeholder=(
                        "Describe your experiment: technique, instrument, "
                        "expected value ranges, data format…"
                    ),
                    lines=4,
                )

                rules_text = gr.Textbox(
                    label="Quality Rules (natural language, one per line)",
                    placeholder=(
                        "m/z values must be between 100 and 1000 Da.\n"
                        "Signal-to-noise ratio should be greater than 10.\n"
                        "Retention time must increase monotonically."
                    ),
                    lines=5,
                )

                with gr.Row():
                    solver_dropdown_custom = gr.Dropdown(
                        choices=SOLVER_OPTIONS, value="hybrid", label="Solver"
                    )
                    explain_check_custom = gr.Checkbox(
                        value=True,
                        label="LLM Explanations",
                        info="Strongly recommended for custom data",
                    )

                with gr.Accordion("Advanced Generation Options", open=False):
                    with gr.Row():
                        n_slider_custom = gr.Slider(
                            minimum=50, maximum=500, step=10, value=150,
                            label="Dataset Size (n, if generating)",
                        )
                        anomaly_rate_custom = gr.Slider(
                            minimum=0.01, maximum=0.99, step=0.01, value=0.10,
                            label="Anomaly Rate (if generating)",
                        )
                    with gr.Row():
                        seed_custom    = gr.Number(value=42, label="Random Seed", precision=0, minimum=0, maximum=4294967295)
                        inject_global_custom = gr.Checkbox(
                            value=False, label="Inject Global Anomalies"
                        )

            # ── Run button ────────────────────────────────────────────────
            run_btn = gr.Button("▶  Run Detection", variant="primary", size="lg")
            run_status = gr.HTML(
                '<p class="status-info">Ready.</p>',
                label="Run Status",
            )

        # ── RIGHT PANEL: Results ─────────────────────────────────────────
        with gr.Column(scale=2):
            rp = build_results_panel()

    # ════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    # ── A0: Show/hide panels on mode change ───────────────────────────
    def on_mode_change(mode: str):
        """Toggle built-in vs custom panel visibility."""
        is_builtin = (mode == "Built-in Experiment")
        return (
            gr.update(visible=is_builtin),   # builtin_panel
            gr.update(visible=not is_builtin) # custom_panel
        )

    mode_radio.change(
        fn=on_mode_change,
        inputs=[mode_radio],
        outputs=[builtin_panel, custom_panel],
    )

    # ── A1: Update template info when experiment type changes ─────────
    def on_exp_type_change(exp_type: str) -> str:
        """
        Fetch template from backend, return HTML snippet with:
            - experiment description (first 200 chars)
            - number of rules
            - list of rule descriptions (bullet list)
        """
        try:
            tmpl = get_backend().get_experiment_template(exp_type)
            rule_bullets = "".join(
                f"<li>{r}</li>" for r in tmpl.natural_language_rules
            )
            return (
                f'<div style="background:#1E293B; border-radius:6px; '
                f'padding:12px; font-size:.8rem; color:#94A3B8;">'
                f'<b style="color:#0EA5E9;">{len(tmpl.rules)} rules loaded:</b>'
                f'<ul style="margin:6px 0 0 16px;">{rule_bullets}</ul>'
                f'</div>'
            )
        except Exception as e:
            return f'<p class="status-err">Could not load template: {e}</p>'

    exp_type_dropdown.change(
        fn=on_exp_type_change,
        inputs=[exp_type_dropdown],
        outputs=[template_info],
    )

    # ── A2: Run detection (built-in mode) ─────────────────────────────
    def run_builtin(
        exp_type, n, anomaly_rate, seed, inject_global, solver, explain
    ):
        """
        Execute run_basic_experiment(), update all result panel components.

        Yields intermediate status updates via gr.Progress so the UI
        does not appear frozen during long SA runs.

        Returns a tuple of updates for:
            run_status, status_html, metrics_html, data_preview_df,
            anomaly_df, violations_df, explanations_html, pipeline_state
        """
        # 1. Reset panel
        yield (
            gr.update(value='<p class="status-info">⏳ Running detection…</p>'),
            gr.update(value='<p class="status-info">⏳ Running…</p>'),
            gr.update(value='<p class="status-info">…</p>'),
            gr.update(value=None),
            gr.update(value=None),
            gr.update(value=None),
            gr.update(value='<p class="status-info">…</p>'),
            None,  # pipeline_state
        )

        # 2. Call backend
        result, err = safe_run_basic_experiment(
            experiment_type=exp_type,
            solver_name=solver,
            n=int(n),
            anomaly_rate=anomaly_rate,
            seed=int(seed),
            inject_global=inject_global,
            explain=explain,
        )

        if err:
            error_html = f'<p class="status-err">✗ {err}</p>'
            yield (
                gr.update(value=error_html),
                gr.update(value=error_html),
                gr.update(value='<p class="status-info">—</p>'),
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value='<p class="status-info">—</p>'),
                None,
            )
            return

        # 3. Build display data
        ar   = result.anomaly_result
        spec = result.experiment_spec

        status_line = result_to_status_line(
            n_anomalies=len(ar.anomalies),
            elapsed=ar.elapsed_seconds,
            solver_used=ar.solver_used,
            feasible=result.eval_metrics.feasible if result.eval_metrics else None,
        )
        status_html    = f'<p class="status-ok">✓ {status_line}</p>'
        metrics_html   = build_metrics_html(result.eval_metrics)
        preview_df     = measurements_preview_dataframe(
                             spec.measurements, anomaly_indices=ar.anomalies
                         )
        anomaly_df     = build_anomaly_df(
                             ar.anomalies, spec.measurements,
                             ar.violations_per_rule, ar.explanations
                         )
        violations_df  = build_violations_df(ar.violations_per_rule, spec.rules)
        expl_html      = _build_explanations_html(ar.explanations)

        run_status_html = f'<p class="status-ok">✓ Done in {ar.elapsed_seconds:.2f}s</p>'

        yield (
            gr.update(value=run_status_html),
            gr.update(value=status_html),
            gr.update(value=metrics_html),
            gr.update(value=preview_df),
            gr.update(value=anomaly_df),
            gr.update(value=violations_df),
            gr.update(value=expl_html),
            result,  # saved in pipeline_state
        )

    run_btn.click(
        fn=run_builtin,
        inputs=[
            exp_type_dropdown, n_slider, anomaly_rate_slider,
            seed_number, inject_global_check, solver_dropdown, explain_check,
        ],
        outputs=[
            run_status,
            rp["status_html"],
            rp["metrics_html"],
            rp["data_preview_df"],
            rp["anomaly_df"],
            rp["violations_df"],
            rp["explanations_html"],
            pipeline_state,
        ],
    )

    # ── A3: Run detection (custom / LLM mode) ─────────────────────────
    def run_custom(
        csv_file, exp_type_gen, description, rules_text,
        solver, explain, n, anomaly_rate, seed, inject_global,
        mode,
    ):
        """
        Execute run_full_pipeline() with the provided inputs.

        Triggered by the same run_btn; the mode radio value is passed as
        a last argument to gate which branch executes.

        If mode == "Built-in Experiment" this function is a no-op
        (run_builtin handles it via a separate .click() connection —
        Gradio supports multiple .click() outputs by checking mode in
        a unified callback; see the combined approach below).
        """
        # NOTE: In the actual implementation, combine run_builtin and run_custom
        # into one callback that branches on `mode`:
        #
        # def on_run(mode, exp_type, csv_file, description, ...):
        #     if mode == "Built-in Experiment":
        #         return run_builtin(exp_type, ...)
        #     else:
        #         return run_custom(csv_file, description, ...)
        #
        # This avoids duplicating the output list wiring.
        ...

    # ── A4: Download result JSON ───────────────────────────────────────
    def on_download(pipeline_result):
        """
        Save the stored PipelineResult to disk and return the file path
        for gr.File to serve as a download.

        Returns (gr.update for download_file, gr.update for run_status).
        """
        if pipeline_result is None:
            return (
                gr.update(visible=False),
                gr.update(value='<p class="status-err">No result to download.</p>'),
            )
        path, msg = safe_save_results(pipeline_result)
        if path:
            return (
                gr.update(value=path, visible=True),
                gr.update(value=f'<p class="status-ok">✓ {msg}</p>'),
            )
        return (
            gr.update(visible=False),
            gr.update(value=f'<p class="status-err">✗ {msg}</p>'),
        )

    rp["download_btn"].click(
        fn=on_download,
        inputs=[pipeline_state],
        outputs=[rp["download_file"], run_status],
    )
```

> **Implementation note:** The combined callback pattern for the Run button
> should use a single `on_run` function that receives `mode_radio` as an
> input and branches internally. Wire all inputs (both panels) to this
> callback; Gradio passes the current values regardless of panel visibility,
> so unused values are simply ignored.

---

### 5.8 `ui/tabs/config_tab.py`

**Purpose:** Implement Tab 2 — Configuration (use cases 9, 15).
Reads the live config from the backend and renders one widget per
meaningful config key. Save writes back to `config.yaml` via
`update_config()`; Reload pulls fresh values from disk.

```python
"""
config_tab.py
-------------
Tab 2: Configuration

Sections (gr.Accordion):
    LLM Provider
        provider (dropdown: ollama / anthropic / openai)
        model    (textbox)
        base_url (textbox, shown only for ollama)
        api_key  (textbox, password, shown for anthropic/openai)
        temperature (slider 0–1)
        timeout_seconds (number)
        max_retries (number)

    Solver
        default (dropdown: hybrid / sa / csp)
        ── SA Parameters ──
        T_initial (number)
        T_final (number)
        cooling (number, 0.9–1.0)
        max_iter (number)
        alpha (number)
        beta (number)
        gamma (number)
        seed (number)
        ── CSP Parameters ──
        max_removals (number)
        ── Hybrid Parameters ──
        time_limit_csp (number)
        max_removals_csp (number)
        plateau_iterations (number)
        restart_temperature_multiplier (number)
        max_restarts (number)

    Generator
        seed (number)
        individual_anomaly_rate (slider)
        global_anomaly_rate (slider)

Actions:
    [Save to config.yaml]  [Reload from disk]
    status strip (gr.HTML)

State: none (config is always fetched fresh from backend)
"""

import gradio as gr
from ui.backend_bridge import get_backend, safe_update_config, safe_reload_config
from ui.utils.constants import LLM_PROVIDERS, SOLVER_OPTIONS


def _load_current_config() -> dict:
    """Fetch the active backend config and return it as a flat dict."""
    return get_backend().config


def build_config_tab() -> None:
    """
    Build and wire Tab 2 inside the active gr.Blocks context.

    Each widget is initialized with the current backend config value.
    The save callback assembles a nested dict from all widget values
    and calls safe_update_config().
    """

    # ── Read initial config ────────────────────────────────────────────
    cfg = _load_current_config()
    llm_cfg  = cfg.get("llm", {})
    llm_p    = llm_cfg.get("params", {})
    sol_cfg  = cfg.get("solver", {})
    sa_cfg   = sol_cfg.get("sa", {})
    csp_cfg  = sol_cfg.get("csp", {})
    hyb_cfg  = sol_cfg.get("hybrid", {})
    sa_kw    = hyb_cfg.get("sa_kwargs", {})
    gen_cfg  = cfg.get("generator", {})

    gr.HTML('<div class="section-header">⚙ System Configuration</div>')
    gr.Markdown(
        "Changes apply immediately when you click **Save**. "
        "The backend singleton is updated in-memory and the file is rewritten. "
        "Use **Reload** to discard in-memory edits and re-read the file."
    )

    # ── LLM Provider ──────────────────────────────────────────────────
    with gr.Accordion("🤖 LLM Provider", open=True):
        with gr.Row():
            llm_provider = gr.Dropdown(
                choices=LLM_PROVIDERS,
                value=llm_cfg.get("provider", "ollama"),
                label="Provider",
            )
            llm_model = gr.Textbox(
                value=llm_p.get("model", "llama3.2"),
                label="Model Name",
                placeholder="llama3.2 / claude-sonnet-4-6 / gpt-4o-mini",
            )
        with gr.Row():
            llm_base_url = gr.Textbox(
                value=llm_p.get("base_url", "http://localhost:11434"),
                label="Base URL (Ollama only)",
                placeholder="http://localhost:11434",
            )
            llm_api_key = gr.Textbox(
                value=llm_p.get("api_key", ""),
                label="API Key (Anthropic / OpenAI)",
                type="password",
                placeholder="sk-ant-…  /  sk-…",
            )
        with gr.Row():
            llm_temperature = gr.Slider(
                minimum=0.0, maximum=1.0, step=0.05,
                value=llm_p.get("temperature", 0.1),
                label="Temperature",
                info="Lower = more deterministic JSON output",
            )
            llm_timeout = gr.Number(
                value=llm_p.get("timeout_seconds", 120),
                label="Timeout (seconds)",
                precision=0,
            )
            llm_retries = gr.Number(
                value=llm_p.get("max_retries", 3),
                label="Max Retries",
                precision=0,
            )

    # ── Solver ────────────────────────────────────────────────────────
    with gr.Accordion("🔧 Solver Settings", open=True):

        solver_default = gr.Dropdown(
            choices=SOLVER_OPTIONS,
            value=sol_cfg.get("default", "hybrid"),
            label="Default Solver",
        )

        with gr.Accordion("SA (Simulated Annealing) Parameters", open=False):
            with gr.Row():
                sa_T_initial = gr.Number(value=sa_cfg.get("T_initial", 1.0),
                                          label="T_initial", precision=4)
                sa_T_final   = gr.Number(value=sa_cfg.get("T_final", 0.001),
                                          label="T_final", precision=6)
                sa_cooling   = gr.Number(value=sa_cfg.get("cooling", 0.995),
                                          label="Cooling", precision=4)
            with gr.Row():
                sa_max_iter  = gr.Number(value=sa_cfg.get("max_iter", 250000),
                                          label="Max Iterations", precision=0)
                sa_alpha     = gr.Number(value=sa_cfg.get("alpha", 100.0),
                                          label="α (hard weight)", precision=1)
                sa_beta      = gr.Number(value=sa_cfg.get("beta", 10.0),
                                          label="β (soft weight)", precision=1)
                sa_gamma     = gr.Number(value=sa_cfg.get("gamma", 1.0),
                                          label="γ (removal weight)", precision=2)

        with gr.Accordion("CSP Parameters", open=False):
            csp_max_removals = gr.Number(
                value=csp_cfg.get("max_removals", 50),
                label="Max Removals (safety limit)",
                precision=0,
            )

        with gr.Accordion("Hybrid Parameters", open=False):
            with gr.Row():
                hyb_time_limit    = gr.Number(
                    value=hyb_cfg.get("time_limit_csp", 15),
                    label="CSP Time Limit (s)", precision=1)
                hyb_max_rem_csp   = gr.Number(
                    value=hyb_cfg.get("max_removals_csp", 50),
                    label="CSP Max Removals", precision=0)
            with gr.Row():
                hyb_plateau       = gr.Number(
                    value=hyb_cfg.get("plateau_iterations", 500),
                    label="Plateau Iterations", precision=0)
                hyb_restarts      = gr.Number(
                    value=hyb_cfg.get("max_restarts", 3),
                    label="Max Restarts", precision=0)
                hyb_T_mult        = gr.Number(
                    value=hyb_cfg.get("restart_temperature_multiplier", 2.0),
                    label="Restart T Multiplier", precision=2)

    # ── Generator ────────────────────────────────────────────────────
    with gr.Accordion("🧬 Generator Settings", open=False):
        with gr.Row():
            gen_seed = gr.Number(
                value=gen_cfg.get("seed", 16),
                label="Default Seed",
                precision=0,
            )
            gen_ind_rate = gr.Slider(
                minimum=0.01, maximum=0.50, step=0.01,
                value=gen_cfg.get("individual_anomaly_rate", 0.25),
                label="Default Individual Anomaly Rate",
            )
            gen_glob_rate = gr.Slider(
                minimum=0.01, maximum=0.50, step=0.01,
                value=gen_cfg.get("global_anomaly_rate", 0.20),
                label="Default Global Anomaly Rate",
            )

    # ── Action buttons + status ──────────────────────────────────────
    with gr.Row():
        save_btn   = gr.Button("💾  Save to config.yaml", variant="primary")
        reload_btn = gr.Button("🔄  Reload from Disk",   variant="secondary")

    cfg_status = gr.HTML('<p class="status-info">No changes made yet.</p>')

    # ════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    def on_save(
        provider, model, base_url, api_key, temperature, timeout, retries,
        default_solver,
        t_init, t_final, cooling, max_iter, alpha, beta, gamma,
        csp_max_rem,
        hyb_tl, hyb_mr, hyb_plateau, hyb_restarts, hyb_tmult,
        gen_seed_val, gen_ind, gen_glob,
    ) -> str:
        """
        Assemble a nested config dict from all widget values and call
        safe_update_config(). Returns status HTML.

        The nested structure mirrors config.yaml exactly so _deep_merge
        in the backend can apply it correctly.
        """
        updates = {
            "llm": {
                "provider": provider,
                "params": {
                    "model": model,
                    "base_url": base_url,
                    "api_key": api_key,
                    "temperature": temperature,
                    "timeout_seconds": int(timeout),
                    "max_retries": int(retries),
                },
            },
            "solver": {
                "default": default_solver,
                "sa": {
                    "T_initial": t_init,
                    "T_final":   t_final,
                    "cooling":   cooling,
                    "max_iter":  int(max_iter),
                    "alpha": alpha, "beta": beta, "gamma": gamma,
                },
                "csp": {"max_removals": int(csp_max_rem)},
                "hybrid": {
                    "time_limit_csp": hyb_tl,
                    "max_removals_csp": int(hyb_mr),
                    "plateau_iterations": int(hyb_plateau),
                    "max_restarts": int(hyb_restarts),
                    "restart_temperature_multiplier": hyb_tmult,
                },
            },
            "generator": {
                "seed": int(gen_seed_val),
                "individual_anomaly_rate": gen_ind,
                "global_anomaly_rate": gen_glob,
            },
        }
        ok, msg = safe_update_config(updates)
        css_class = "status-ok" if ok else "status-err"
        icon = "✓" if ok else "✗"
        return f'<p class="{css_class}">{icon} {msg}</p>'

    save_btn.click(
        fn=on_save,
        inputs=[
            llm_provider, llm_model, llm_base_url, llm_api_key,
            llm_temperature, llm_timeout, llm_retries,
            solver_default,
            sa_T_initial, sa_T_final, sa_cooling, sa_max_iter,
            sa_alpha, sa_beta, sa_gamma,
            csp_max_removals,
            hyb_time_limit, hyb_max_rem_csp, hyb_plateau,
            hyb_restarts, hyb_T_mult,
            gen_seed, gen_ind_rate, gen_glob_rate,
        ],
        outputs=[cfg_status],
    )

    def on_reload() -> tuple:
        """
        Call safe_reload_config() and return updated values for every widget.

        Returns a tuple matching the widget list in outputs= (one value per widget).
        Widget order must match the outputs= list exactly.
        """
        cfg, msg = safe_reload_config()
        ok = cfg is not None
        if not ok:
            status = f'<p class="status-err">✗ {msg}</p>'
            # Return gr.update() (no-op) for all widgets
            no_ops = [gr.update()] * 23  # one per widget
            return (*no_ops, status)

        llm  = cfg.get("llm", {})
        lp   = llm.get("params", {})
        sol  = cfg.get("solver", {})
        sa   = sol.get("sa", {})
        csp  = sol.get("csp", {})
        hyb  = sol.get("hybrid", {})
        gen  = cfg.get("generator", {})

        status = f'<p class="status-ok">✓ {msg}</p>'
        return (
            gr.update(value=llm.get("provider", "ollama")),
            gr.update(value=lp.get("model", "llama3.2")),
            gr.update(value=lp.get("base_url", "http://localhost:11434")),
            gr.update(value=lp.get("api_key", "")),
            gr.update(value=lp.get("temperature", 0.1)),
            gr.update(value=lp.get("timeout_seconds", 120)),
            gr.update(value=lp.get("max_retries", 3)),
            gr.update(value=sol.get("default", "hybrid")),
            gr.update(value=sa.get("T_initial", 1.0)),
            gr.update(value=sa.get("T_final", 0.001)),
            gr.update(value=sa.get("cooling", 0.995)),
            gr.update(value=sa.get("max_iter", 250000)),
            gr.update(value=sa.get("alpha", 100.0)),
            gr.update(value=sa.get("beta", 10.0)),
            gr.update(value=sa.get("gamma", 1.0)),
            gr.update(value=csp.get("max_removals", 50)),
            gr.update(value=hyb.get("time_limit_csp", 15)),
            gr.update(value=hyb.get("max_removals_csp", 50)),
            gr.update(value=hyb.get("plateau_iterations", 500)),
            gr.update(value=hyb.get("max_restarts", 3)),
            gr.update(value=hyb.get("restart_temperature_multiplier", 2.0)),
            gr.update(value=gen.get("seed", 16)),
            gr.update(value=gen.get("individual_anomaly_rate", 0.25)),
            gr.update(value=gen.get("global_anomaly_rate", 0.20)),
            status,
        )

    reload_btn.click(
        fn=on_reload,
        inputs=[],
        outputs=[
            llm_provider, llm_model, llm_base_url, llm_api_key,
            llm_temperature, llm_timeout, llm_retries,
            solver_default,
            sa_T_initial, sa_T_final, sa_cooling, sa_max_iter,
            sa_alpha, sa_beta, sa_gamma,
            csp_max_removals,
            hyb_time_limit, hyb_max_rem_csp, hyb_plateau,
            hyb_restarts, hyb_T_mult,
            gen_seed, gen_ind_rate, gen_glob_rate,
            cfg_status,
        ],
    )
```

---

### 5.9 `ui/tabs/benchmark_tab.py`

**Purpose:** Implement Tab 3 — Benchmark & Evaluation (use cases 7, 11, 14).

```python
"""
benchmark_tab.py
----------------
Tab 3: Benchmark & Evaluation

Left panel (controls):
    experiment type checkboxes (ms1, dda, proteomics, isotope)
    anomaly rates multi-select or range inputs
    options:
        inject_global (checkbox)
        include_csp (checkbox)
        small_threshold (number)
        max_csp_removals (number)
    [▶ Run Benchmark] button

Right panel (results):
    status HTML strip
    summary table (gr.DataFrame)
    SA configs info (HTML, static from list_sa_benchmark_configs())
    tabs:
        [F1 Heatmap]   → gr.Image (PNG from results/)
        [Time Boxplot] → gr.Image (PNG from results/)
        [Convergence]  → gr.Gallery (multiple PNGs)
    raw CSV download (gr.File)

State:
    benchmark_state : gr.State(None) — holds the last BenchmarkResult
"""

import gradio as gr
import pandas as pd
from pathlib import Path

from ui.backend_bridge import get_backend, safe_run_benchmark
from ui.utils.formatters import benchmark_df_to_summary_html
from ui.utils.constants import EXPERIMENT_TYPES, EXPERIMENT_LABELS


_RESULTS_DIR = Path(__file__).parent.parent.parent / "results"


def _load_image_if_exists(path: Path):
    """Return the path string if the PNG exists, else None."""
    return str(path) if path.exists() else None


def build_benchmark_tab() -> None:
    """
    Build and wire Tab 3 inside the active gr.Blocks context.
    """
    benchmark_state = gr.State(None)

    with gr.Row(equal_height=False):

        # ── LEFT: Controls ──────────────────────────────────────────────
        with gr.Column(scale=1, min_width=300):
            gr.HTML('<div class="section-header">📊 Benchmark Configuration</div>')

            # SA configs info box (static, loaded once)
            sa_configs = get_backend().list_sa_benchmark_configs()
            sa_info_lines = [
                f"<b>{name}</b>: α={p['alpha']} β={p['beta']} "
                f"γ={p['gamma']} cool={p['cooling']}"
                for name, p in sa_configs.items()
            ]
            gr.HTML(
                '<div style="background:#1E293B; border-radius:6px; '
                'padding:10px 14px; font-size:.78rem; color:#94A3B8; '
                'margin-bottom:12px;">'
                '<b style="color:#0EA5E9;">SA Configurations:</b><br>'
                + "<br>".join(sa_info_lines)
                + "</div>"
            )

            exp_type_checks = gr.CheckboxGroup(
                choices=[(EXPERIMENT_LABELS[t], t) for t in EXPERIMENT_TYPES],
                value=EXPERIMENT_TYPES,
                label="Experiment Types",
            )

            anomaly_rates_check = gr.CheckboxGroup(
                choices=["5%", "10%", "20%", "30%"],
                value=["5%", "10%", "20%", "30%"],
                label="Anomaly Rates",
                info="Rates swept during benchmark generation",
            )

            with gr.Row():
                inject_global_chk = gr.Checkbox(
                    value=True, label="Inject Global Anomalies"
                )
                include_csp_chk = gr.Checkbox(
                    value=True, label="Include CSP Solver"
                )

            with gr.Accordion("Advanced Options", open=False):
                with gr.Row():
                    small_threshold_num = gr.Number(
                        value=150, label="CSP Instance Size Limit", precision=0
                    )
                    max_csp_rem_num = gr.Number(
                        value=50, label="CSP Max Removals", precision=0
                    )

            bench_btn = gr.Button(
                "▶  Run Benchmark", variant="primary", size="lg"
            )
            bench_run_status = gr.HTML('<p class="status-info">Ready.</p>')

        # ── RIGHT: Results ───────────────────────────────────────────────
        with gr.Column(scale=2):
            gr.HTML('<div class="section-header">📈 Results</div>')

            bench_status_html = gr.HTML(
                '<p class="status-info">Run the benchmark to see results.</p>'
            )

            gr.HTML('<div class="section-header" style="margin-top:16px;">Summary Table</div>')
            summary_html = gr.HTML(
                '<p class="status-info">—</p>', label="Mean metrics per solver × type"
            )

            with gr.Tabs():

                with gr.TabItem("F1 Heatmap"):
                    heatmap_image = gr.Image(
                        label="F1 Score: Solver × Anomaly Rate",
                        type="filepath",
                        value=_load_image_if_exists(
                            _RESULTS_DIR / "heatmap_f1.png"
                        ),
                        interactive=False,
                    )

                with gr.TabItem("Time Boxplot"):
                    boxplot_image = gr.Image(
                        label="Execution Time per Solver",
                        type="filepath",
                        value=_load_image_if_exists(
                            _RESULTS_DIR / "time_boxplot.png"
                        ),
                        interactive=False,
                    )

                with gr.TabItem("Convergence Curves"):
                    gr.Markdown(
                        "SA energy convergence curves per experiment instance. "
                        "Generated after benchmark run."
                    )
                    convergence_gallery = gr.Gallery(
                        label="Convergence Curves",
                        columns=2,
                        object_fit="contain",
                        height="auto",
                    )

                with gr.TabItem("Raw Metrics Table"):
                    raw_df = gr.DataFrame(
                        label="Per-(instance, solver) metrics",
                        interactive=False,
                        wrap=False,
                    )

            with gr.Row():
                dl_csv_btn  = gr.Button("⬇  Download Results CSV", variant="secondary")
                dl_csv_file = gr.File(visible=False, label="benchmark_results.csv")

    # ════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    def _parse_rate_checkboxes(checked: list) -> list:
        """Convert ["5%", "10%", ...] → [0.05, 0.10, ...]."""
        mapping = {"5%": 0.05, "10%": 0.10, "20%": 0.20, "30%": 0.30}
        return [mapping[c] for c in checked if c in mapping]

    def on_run_benchmark(
        exp_types, rate_checks, inject_global,
        include_csp, small_threshold, max_csp_rem,
        progress=gr.Progress(track_tqdm=True),
    ):
        """
        Call safe_run_benchmark() with parsed inputs.

        Yields an intermediate 'running' state before calling the backend,
        then yields the final results once done.

        Output order must match outputs= list.
        """
        # Status: running
        yield (
            gr.update(value='<p class="status-info">⏳ Running benchmark…</p>'),
            gr.update(value='<p class="status-info">⏳ Running…</p>'),
            gr.update(value='<p class="status-info">…</p>'),
            gr.update(value=None),   # heatmap
            gr.update(value=None),   # boxplot
            gr.update(value=None),   # gallery
            gr.update(value=None),   # raw_df
            None,                    # benchmark_state
        )

        rates = _parse_rate_checkboxes(rate_checks)
        if not rates:
            rates = [0.05, 0.10, 0.20, 0.30]

        result, err = safe_run_benchmark(
            experiment_types=exp_types or EXPERIMENT_TYPES,
            anomaly_rates=rates,
            inject_global=inject_global,
            include_csp=include_csp,
            small_threshold=int(small_threshold),
            max_csp_removals=int(max_csp_rem),
        )

        if err:
            err_html = f'<p class="status-err">✗ {err}</p>'
            yield (
                gr.update(value=err_html),
                gr.update(value=err_html),
                gr.update(value='<p class="status-info">—</p>'),
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value=None),
                None,
            )
            return

        df  = result.df
        smr = result.summary

        # Build summary HTML table
        smr_html = benchmark_df_to_summary_html(smr) if not smr.empty else "—"

        # Collect convergence PNGs
        conv_paths = sorted(_RESULTS_DIR.glob("convergence_*.png"))
        gallery_items = [(str(p), p.stem.replace("convergence_", ""))
                         for p in conv_paths]

        heatmap_path = _load_image_if_exists(_RESULTS_DIR / "heatmap_f1.png")
        boxplot_path = _load_image_if_exists(_RESULTS_DIR / "time_boxplot.png")

        n_sol = df["solver"].nunique() if not df.empty else 0
        status = (
            f'✓ Benchmark complete — {len(df)} records '
            f'across {n_sol} solver(s)'
        )

        yield (
            gr.update(value=f'<p class="status-ok">{status}</p>'),
            gr.update(value=f'<p class="status-ok">{status}</p>'),
            gr.update(value=smr_html),
            gr.update(value=heatmap_path),
            gr.update(value=boxplot_path),
            gr.update(value=gallery_items),
            gr.update(value=df if not df.empty else None),
            result,
        )

    bench_btn.click(
        fn=on_run_benchmark,
        inputs=[
            exp_type_checks, anomaly_rates_check, inject_global_chk,
            include_csp_chk, small_threshold_num, max_csp_rem_num,
        ],
        outputs=[
            bench_run_status,
            bench_status_html,
            summary_html,
            heatmap_image,
            boxplot_image,
            convergence_gallery,
            raw_df,
            benchmark_state,
        ],
    )

    def on_dl_csv(bench_result):
        """Serve the benchmark CSV file for download."""
        if bench_result is None:
            return (
                gr.update(visible=False),
                gr.update(value='<p class="status-err">No benchmark results to download.</p>'),
            )
        csv_path = _RESULTS_DIR / "benchmark_results.csv"
        if csv_path.exists():
            return (
                gr.update(value=str(csv_path), visible=True),
                gr.update(value='<p class="status-ok">✓ CSV ready for download.</p>'),
            )
        return (
            gr.update(visible=False),
            gr.update(value='<p class="status-err">CSV file not found.</p>'),
        )

    dl_csv_btn.click(
        fn=on_dl_csv,
        inputs=[benchmark_state],
        outputs=[dl_csv_file, bench_run_status],
    )
```

---

### 5.10 `ui/app.py`

**Purpose:** Entry point. Assembles all tabs inside a single `gr.Blocks` instance
and launches the server.

```python
"""
app.py
------
Main entry point for the Anomaly Detection System GUI.

Run with:
    python ui/app.py
    # or
    python ui/app.py --port 7860 --share

Initialises the singleton backend (via backend_bridge.get_backend()),
then assembles all tabs and launches the Gradio server.
"""

import argparse
import gradio as gr

# Force backend initialisation early so import errors are caught at startup
from ui.backend_bridge import get_backend
from ui.tabs.detection_tab  import build_detection_tab
from ui.tabs.config_tab     import build_config_tab
from ui.tabs.benchmark_tab  import build_benchmark_tab
from ui.utils.constants     import APP_CSS


def build_app() -> gr.Blocks:
    """
    Assemble the complete Gradio application.

    Returns a fully wired gr.Blocks instance ready to be launched.
    """
    with gr.Blocks(
        title="Anomaly Detection System",
        theme=gr.themes.Base(
            primary_hue="sky",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        ),
        css=APP_CSS,
    ) as app:

        # ── App header ───────────────────────────────────────────────────
        gr.HTML(
            """
            <div style="display:flex; align-items:center; gap:16px;
                        padding:20px 0 8px 0;">
                <div style="font-size:2rem; line-height:1;">🔬</div>
                <div>
                    <div style="color:#F1F5F9; font-size:1.4rem;
                                font-weight:700; letter-spacing:-.01em;">
                        Anomaly Detection System
                    </div>
                    <div style="color:#64748B; font-size:.8rem;
                                font-family:'JetBrains Mono',monospace;">
                        Mass Spectrometry &amp; Proteomics · CSP · SA · LLM Pipeline
                    </div>
                </div>
            </div>
            """
        )

        # ── Main tabs ────────────────────────────────────────────────────
        with gr.Tabs():

            with gr.TabItem("🧪  Detection"):
                build_detection_tab()

            with gr.TabItem("⚙  Configuration"):
                build_config_tab()

            with gr.TabItem("📊  Benchmark"):
                build_benchmark_tab()

        # ── Footer ───────────────────────────────────────────────────────
        gr.HTML(
            '<div style="text-align:center; color:#334155; '
            'font-size:.72rem; padding:16px 0;">'
            'Anomaly Detection System · AI &amp; Simulation Course'
            '</div>'
        )

    return app


def main():
    parser = argparse.ArgumentParser(
        description="Launch the Anomaly Detection System GUI."
    )
    parser.add_argument("--port",   type=int, default=7860, help="Server port")
    parser.add_argument("--host",   type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--share",  action="store_true", help="Create a public link")
    parser.add_argument("--debug",  action="store_true", help="Enable Gradio debug mode")
    args = parser.parse_args()

    # Warm up the singleton backend before the server starts
    print("Initialising backend…")
    get_backend()
    print("Backend ready.")

    app = build_app()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        debug=args.debug,
        show_error=True,   # surface Python tracebacks in the UI during development
    )


if __name__ == "__main__":
    main()
```

---

## 6. State Management

| State object | Type | Owner | Purpose |
|---|---|---|---|
| `pipeline_state` | `gr.State(None)` | `detection_tab` | Holds the last `PipelineResult`; used by the download callback |
| `benchmark_state` | `gr.State(None)` | `benchmark_tab` | Holds the last `BenchmarkResult`; used by CSV download |

No state is shared across tabs. The backend singleton (`get_backend()`) is
the only cross-tab resource and it is thread-safe via a lock.

---

## 7. Callback Input/Output Reference

### Detection tab: `run_builtin` (the unified `on_run` callback)

| Direction | Component | Widget variable |
|---|---|---|
| Input | Mode radio | `mode_radio` |
| Input | Experiment type | `exp_type_dropdown` |
| Input | N | `n_slider` |
| Input | Anomaly rate | `anomaly_rate_slider` |
| Input | Seed | `seed_number` |
| Input | Inject global | `inject_global_check` |
| Input | Solver | `solver_dropdown` |
| Input | Explain | `explain_check` |
| Input | CSV file | `csv_file_upload` |
| Input | Gen type | `experiment_type_gen` |
| Input | Description | `description_text` |
| Input | Rules text | `rules_text` |
| Input | Solver (custom) | `solver_dropdown_custom` |
| Input | Explain (custom) | `explain_check_custom` |
| Input | N (custom) | `n_slider_custom` |
| Input | Rate (custom) | `anomaly_rate_custom` |
| Input | Seed (custom) | `seed_custom` |
| Input | Inject (custom) | `inject_global_custom` |
| Output | Run status | `run_status` |
| Output | Status HTML | `rp["status_html"]` |
| Output | Metrics HTML | `rp["metrics_html"]` |
| Output | Data preview DF | `rp["data_preview_df"]` |
| Output | Anomaly DF | `rp["anomaly_df"]` |
| Output | Violations DF | `rp["violations_df"]` |
| Output | Explanations HTML | `rp["explanations_html"]` |
| Output | State | `pipeline_state` |

### Config tab: `on_save`

24 widget inputs → 1 status HTML output.

### Config tab: `on_reload`

0 inputs → 24 widget updates + 1 status HTML output.

### Benchmark tab: `on_run_benchmark`

6 inputs → 8 outputs (status ×2, summary HTML, heatmap, boxplot, gallery, raw DF, state).

---

## 8. Error Handling Strategy

1. **Every backend call** goes through a `safe_*` wrapper in `backend_bridge.py`
   that catches all exceptions and returns `(result, error_string)`.
2. **Every callback** checks the error string; if non-empty it renders a styled
   `<p class="status-err">` HTML and returns early without updating data widgets.
3. **`LLMUnavailableError`** surfaces a specific message explaining how to configure
   a provider (rather than a generic error).
4. **Long-running callbacks** (SA, benchmark) use `yield` to push a "running" state
   before calling the backend, so the UI never appears frozen.
5. **File downloads** (`gr.File`) remain hidden (`visible=False`) until a valid file
   path is available.

---

## 9. Running the Application

```bash
# From the project root
python ui/app.py

# With a public share link
python ui/app.py --share

# On a different port
python ui/app.py --port 8080

# Debug mode (Python tracebacks visible in browser)
python ui/app.py --debug
```

`requirements.txt` additions needed:
```
gradio>=4.26.0
```

All other dependencies (`matplotlib`, `pandas`, `pyyaml`, `numpy`) are already
present in the project's `requirements.txt`.

---

## 10. Extension Points

| Extension | Where to add |
|---|---|
| New experiment type | Add to `EXPERIMENT_TYPES` in `constants.py`; the backend already supports it via `experiment_examples.json` |
| New solver | Add to `SOLVER_OPTIONS` in `constants.py`; config tab picks it up automatically |
| New LLM provider | Add to `LLM_PROVIDERS` in `constants.py`; the backend factory handles it |
| Per-anomaly detail drill-down | Add a `gr.DataFrame` row-click callback in `detection_tab.py` that filters `violations_df` by selected anomaly index |
| Live rule editor | Add a `gr.JSON` editor in the detection tab's left panel that lets users modify the loaded template rules before running |
| Multi-result comparison | Add a fourth tab that loads multiple `result_*.json` files and renders side-by-side metric cards |
| Export to PDF/XLSX | Use the existing `pdf` / `xlsx` skills; trigger from a new button in the results panel |
