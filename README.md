# Anomaly Detection in Mass Spectrometry and Proteomics Data

**Course:** Artificial Intelligence and Simulation  
**Techniques:** Constraint Satisfaction Problems (CSP) · Simulated Annealing (SA) · LLM Semantic Agent  
**Domain:** Analytical Chemistry — MS1, DDA, Proteomics, Metabolomics

---

## Overview

This system detects anomalous measurements in mass spectrometry and proteomics experimental datasets. It combines three AI/optimization paradigms:

1. **LLM Pipeline** — A two-step language model agent that (A) parses the experiment context from a natural language description and infers the data schema, then (B) formalizes user-defined quality rules into a typed, structured catalog.
2. **Rule Engine** — A polymorphic evaluation engine supporting 16 rule types across three scopes (individual, global, group), covering domain-specific constraints such as PPM mass error, isotope pattern matching, missed cleavages, charge state validation, and statistical outlier detection.
3. **Solver Engine** — Two interchangeable solvers that find the minimum subset of measurements to remove so that all hard constraints are satisfied: an exact Branch-and-Bound CSP solver for small datasets, and a Simulated Annealing solver for scalable operation on larger ones.

---

## System Architecture

```
User Input (CSV + natural language description + rules)
        │
        ▼
┌───────────────────────────────┐
│       LLM Pipeline            │
│  Step A: ExperimentParser     │  → infers technique, schema, field types
│  Step B: RuleExtractor        │  → formalizes rules referencing real fields
└──────────────┬────────────────┘
               │ ExperimentSpec
               ▼
┌───────────────────────────────┐
│        Rule Engine            │  → evaluates 16 rule types, returns violators
└──────────────┬────────────────┘
               │
               ▼
┌───────────────────────────────┐
│       Solver Engine           │
│  CSP  (exact,  n < 200)       │
│  SA   (scalable, any size)    │  → min |S| s.t. dataset \ S satisfies all hard rules
└──────────────┬────────────────┘
               │
               ▼
     AnomalyResult + LLM Explanations
```

---

## Project Structure

```
Anomaly-Detection-System/
├── config.yaml                  # LLM provider and solver hyperparameters
├── requirements.txt
│
├── src/
│   ├── domain/
│   │   ├── models.py                # Core data structures
│   │   ├── generator.py             # Synthetic dataset generator
│   │   └── experiment_examples.json # Pre-generated JSON instances
│   │
│   ├── llm/
│   │   ├── base_agent.py            # Abstract LLMAgent interface
│   │   ├── prompts.py               # Reusable system prompts
│   │   ├── ollama_agent.py          # Llama 3.2 (local)
│   │   ├── anthropic_agent.py       # Claude (cloud)
│   │   ├── openai_agent.py          # GPT (cloud)
│   │   ├── utils.py                 # Uility functions
│   │   └── factory.py               # Agent factory from config
│   │
│   ├── rules/
│   │   ├── engine.py                # RuleEngine — 16 rule type implementations
│   │   └── loader.py                # JSON dict[] → Rule[]
│   │
│   ├── solvers/
│   │   ├── base_solver.py           # Abstract AnomalySolver interface
│   │   ├── csp_solver.py            # Branch-and-Bound exact solver
│   │   ├── sa_solver.py             # Simulated Annealing solver
│   │   ├── hybrid_solver.py         # Exact solver with fallback to Simulated Annealing
│   │   └── factory.py               # Solver factory from config
│   │
│   ├── evaluation/
│   │   ├── metrics.py               # Precision, recall, F1
│   │   ├── benchmark.py             # Multi-config SA vs CSP runner
│   │   └── plots.py                 # Convergence curves, heatmaps, boxplots
│   │
│   ├── cli.py                       # Unified CLI entry point
│   │
│   └── main.py                     # Backend orchestrator
│
├── tests/                       # Unit tests
│   ├── test_evaluation.py               
│   ├── test_generator.py
│   ├── test_hybrid_solver.py                              
│   ├── test_llm.py               
│   ├── test_models.py               
│   ├── test_rules.py              
│   └── test_solvers.py
│
├── ui/                                   # gradio gui
│   │
│   ├── __init__.py                       # empty; marks ui as a package
│   ├── app.py                            # entry point: builds and launches the app
│   ├── backend_bridge.py                 # singleton backend + safe wrappers
│   │
│   ├── tabs/
│   │   ├── __init__.py
│   │   ├── detection_tab.py              # Tab 1 — run experiments, view results
│   │   ├── config_tab.py                 # Tab 2 — edit and reload configuration
│   │   ├── benchmark_tab.py              # Tab 3 — benchmark solvers, view plots
│   │   ├── generation_tab.py             # Tab 4 — generate dataset, view results
│   │   ├── inspection_tab.py             # Tab 5 — generate dataset, inspect violated rules
│   │   └── results_viewer_tab.py         # Tab 6 — load previous experiment
│   │
│   ├── components/
│   │   ├── __init__.py
│   │   ├── results_panel.py              # reusable anomaly results layout
│   │   ├── metrics_card.py               # P / R / F1 display helpers
│   │   └── violations_table.py           # per-rule violations DataFrame layout
│   │
│   └── utils/
│       ├── __init__.py
│       ├── formatters.py                 # convert domain objects → display strings/dicts
│       └── constants.py                  # palette, labels, shared choice lists
│
│
├── docs/                        # Implementation plans and academic report
│
│
└── results/                     # Output directory (git-ignored)
```

---

## Key Components

### Data Model (`models.py`)

The system uses a fully generic `Measurement` type with a `fields: dict[str, Any]` container, allowing any experimental format to be represented without code changes. The `ExperimentSpec` aggregates the inferred schema, parsed measurements, and formalized rules into a single object passed through the pipeline.

`Rule` objects carry a `RuleType` enum, a `Severity` (hard/soft), a `RuleScope` (individual/global/group), and a `params` dict whose keys depend on the rule type.

### LLM Pipeline (`llm/`)

`LLMAgent` is an abstract class with three methods:

- `parse_experiment_context(description, columns, sample_rows)` — Step A. Identifies the experimental technique and infers field names and types. Returns a structured JSON with an `ExperimentSchema`.
- `parse_rules(user_rules_text, schema, technique)` — Step B. Converts free-text rules into `Rule`-compatible JSON, using the known field names to ensure correct references.
- `explain_anomaly(measurement, violated_rules, technique)` — Step C (post-solver). Generates a domain-specific natural language explanation for each detected anomaly.

Concrete implementations are provided for **Ollama (Llama 3.2)** and **Anthropic (Claude)**. The active provider is selected via `config.yaml`.

### Rule Engine (`rules/engine.py`)

`RuleEngine.evaluate(rule, measurements)` dispatches to one of 16 typed handlers and returns the list of measurement indices that violate the rule. The 16 types are organized by scope:

| Scope | Rule Types |
|---|---|
| Individual | `range`, `threshold`, `ppm_error`, `ratio`, `inter_field`, `sequence_match`, `uniqueness` |
| Global | `zscore`, `iqr_outlier`, `correlation`, `monotonic`, `temporal_jump` |
| Group | `isotope_pattern`, `coverage`, `charge_state`, `missed_cleavages` |

`RuleEngine.cost(rules, measurements, alpha, beta)` computes a weighted energy score used by the SA solver, where hard rule violations are penalized by `alpha` and soft violations by `beta`.

### CSP Solver (`solvers/csp_solver.py`)

Implements Branch-and-Bound search over removal subsets of increasing size. It pre-identifies mandatory removal candidates (measurements violating individual hard rules in isolation) to prioritize branching order. Guaranteed to find the globally minimum removal set, but only practical for `n < 200` due to combinatorial complexity.

### Simulated Annealing Solver (`solvers/sa_solver.py`)

The energy function is:

```
E(S) = α · Σ(hard violations × weight)
     + β · Σ(soft violations × weight)
     + γ · |removed measurements|
```

The `γ` term drives minimization of the removal set size. Two neighborhood operators are used: **flip** (toggle one measurement's active status) and **swap** (exchange two measurements' statuses), controlled by `swap_prob`. Temperature follows a geometric cooling schedule `T(t) = T₀ · cooling^t`. Suitable for arbitrarily large datasets.

### Hybrid Solver (`solvers/hybrid_solver.py`)

Starts with an exact solver (csp_solver) until a time limit is exceeded (or a solution is found and returned); then fallbacks to a metaheuristics solver (sa_solver.py) to take advantage of its capability of obtaining a good solution in a considerably minor execution time. The SA energy function is:

```
E(S) = α · Σ(hard violations × weight)
     + β · Σ(soft violations × weight)
     + γ · (|removed_measurements| - lower_bound)
     + r · (lower_bound - |removed_measurements|)
```

The `r` term penalizes taking a solution with fewer removals than the greatest removal quantity explored by the exact solver (checks for solutions increasing the number of removed measurements once it is sure there is no solution with the current amount of removals).

### Simulator (`domain/generator.py`)

`MassSpecSimulator` generates synthetic datasets for four experiment types, each with domain-specific anomaly injection:

- **MS1** — out-of-range m/z, negative intensity, intensity spikes, low signal-to-noise ratio
- **DDA** — high PPM mass error, invalid charge states, low identification scores, excessive missed cleavages
- **Proteomics** — extreme intensity ratios, zero intensity, duplicate peptides
- **Isotope** — pattern inversion, intensity spikes relative to theoretical distribution

---

## Installation

**Requirements:** Python 3.11+

```bash
# Clone the repository
git clone https://github.com/your-org/spectro_anomaly.git
cd spectro_anomaly

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Configuration

Edit `config.yaml` before running. The most important options:

```yaml
llm:
  provider: ollama          # "ollama" | "anthropic" | "openai"
  params:
    model: llama3.2
    base_url: http://localhost:11434

solver:
  default: hybrid               # "sa" | "csp" | "hybrid"
  sa:
    T_initial:  1.0
    T_final:    0.001
    cooling:    0.995
    max_iter:   250000
    alpha:      100.0       # hard violation weight
    beta:       10.0        # soft violation weight
    gamma:      1.0         # removed measurement weight
    seed:       42
  csp:
    max_removals: 50        # safety search limit
  hybrid:
    time_limit_csp: 15
    max_removals_csp: 50
    plateau_iterations: 500
    restart_temperature_multiplier: 2.0
    max_restarts: 3
    sa_kwargs:
      alpha: 100
      beta: 10
      gamma: 1
      cooling: 0.995
      max_iter: 250000

benchmark:
  n_instances: 20
  solvers: [csp, sa]
```

**To use Ollama (local, default):**

```bash
# Install Ollama from https://ollama.com, then:
ollama pull llama3.2
# Ensure config.yaml has: llm.provider = ollama
```

**To use Claude (cloud):**

```bash
export ANTHROPIC_API_KEY=sk-ant-...
# Set in config.yaml: llm.provider = anthropic
```

---

## Backend Orchestrator

The `AnomalyDetectionBackend` class (`src/main.py`) is the single entry point for all system capabilities. It coordinates the LLM pipeline, rule engine, solvers, evaluation, and configuration management. All interactions—whether via CLI (`cli.py`), GUI (`ui/app.py`), or programmatic use—go through this backend.

Key responsibilities:

- **Experiment registry** – loads built‑in templates from `experiment_examples.json`.
- **Data generation** – creates synthetic datasets via `MassSpecSimulator`.
- **Data loading** – parses user‑supplied CSV files.
- **Detection** – runs experiments in basic (no LLM) or full pipeline mode.
- **Benchmarking** – evaluates solver configurations across experiment types and rates.
- **Configuration** – reads, updates, and persists `config.yaml`.
- **Result persistence** – saves detection results as JSON.

The backend is designed to be free of user I/O, so it can be imported cleanly by CLI, GUI, or test scripts. All heavy objects (LLM agent, solver) are lazily initialised and automatically reset when configuration changes.

---

## Command-Line Interface (CLI)

The system provides a unified command‑line interface (`cli.py`) with seven subcommands. Run `python cli.py <command> --help` for detailed per‑command options.

### `detect` – Run anomaly detection

Two modes:

- **Basic mode** – uses built‑in experiment templates (no LLM).  
- **Pipeline mode** – uses the full LLM pipeline (context extraction + rule formalisation).

```bash
# Basic mode: synthetic MS1 data, hybrid solver
python cli.py detect --type ms1 --n 150 --rate 0.10 --solver hybrid

# Basic mode: real CSV file
python cli.py detect --type dda --input data.csv --delimiter ','

# Pipeline mode: custom data + description + rules
python cli.py detect --pipeline \
    --input data.csv \
    --desc description.txt \
    --rules rules.txt \
    --solver sa \
    --explain
```

Key options:

| Option | Description |
|--------|-------------|
| `--type` | Experiment type (`ms1`, `dda`, `proteomics`, `isotope`). Required in basic mode. |
| `--input` | CSV data file. When omitted, synthetic data is generated. |
| `--pipeline` | Enable the LLM pipeline (requires `--desc` and `--rules`). |
| `--desc` | File with experiment description (pipeline mode). |
| `--rules` | File with natural‑language rules (pipeline mode). |
| `--solver` | Solver to use: `sa`, `csp`, or `hybrid`. Default from config. |
| `--explain` / `--no-explain` | Enable/disable LLM explanations. |
| `--output` | Custom output JSON path. Auto‑named when omitted. |
| `--no-save` | Do not save a result file. |
| `--ground-truth` | JSON file with true anomaly indices for evaluation. |
| `--n`, `--rate`, `--seed` | Synthetic generation parameters. |
| `--global-anomalies` | Inject global/group‑scope anomalies. |

---

### `generate` – Create synthetic benchmark datasets

Generates annotated JSON files (measurements + ground truth). Two modes: single (one rate) or batch (cross‑product of types × rates).

```bash
# Single mode: one experiment type, one rate
python cli.py generate --types ms1 --rate 0.10 --n 200

# Batch mode: sweep types and rates
python cli.py generate --batch --types ms1 dda --rates 0.05 0.10 0.20

# Output to custom directory
python cli.py generate --batch --output custom_instances/
```

Options:

| Option | Description |
|--------|-------------|
| `--types` | Space‑separated list of experiment types. |
| `--rates` | Space‑separated list of anomaly rates (batch mode). |
| `--batch` | Generate cross‑product of types and rates. |
| `--n` | Dataset size (type‑specific default if omitted). |
| `--rate` | Anomaly rate (single mode). |
| `--seed` | Random seed. |
| `--global-anomalies` | Include global/group anomalies. |
| `--output` | Output directory (default: `results/instances/`). |

---

### `benchmark` – Evaluate solvers across configurations

Runs a benchmark comparing SA‑base, SA‑strict, SA‑soft, and optionally CSP. Produces a CSV summary and visualisation plots (F1 heatmap, time boxplot, convergence curves).

```bash
# Default: all experiment types, all anomaly rates
python cli.py benchmark

# Custom types and rates
python cli.py benchmark --types ms1 dda --rates 0.10 0.20

# Disable CSP
python cli.py benchmark --no-csp

# Change CSP size threshold and removal limit
python cli.py benchmark --threshold 200 --max-csp 60
```

Options:

| Option | Description |
|--------|-------------|
| `--types` | Experiment types to benchmark. |
| `--rates` | Anomaly rates to sweep. |
| `--global-anomalies` | Include global/group anomalies. |
| `--no-csp` | Skip the CSP solver. |
| `--threshold` | Max dataset size for CSP (default 150). |
| `--max-csp` | Max removals explored by CSP (default 50). |
| `--output` | Output directory (default `results/`). |
| `--no-plots` | Skip generating plots. |
| `--no-csv` | Skip writing `benchmark_results.csv`. |

---

### `template` – Browse built‑in experiment templates

List all available templates or show details of one.

```bash
# List all templates
python cli.py template list

# Show the MS1 template with formal rule definitions
python cli.py template show ms1 --rules --schema

# Show full context JSON
python cli.py template show proteomics --full
```

Options for `show`:

| Option | Description |
|--------|-------------|
| `--rules` | Display formal rule JSON. |
| `--schema` | Display inferred schema. |
| `--full` | Display complete context JSON. |

---

### `config` – Manage configuration

View, update, or reload `config.yaml` at runtime.

```bash
# View current configuration
python cli.py config view

# Update a single value (dotted key notation)
python cli.py config update solver.default=hybrid

# Update multiple values (numbers/booleans are parsed)
python cli.py config update llm.params.temperature=0.2 benchmark.n_instances=20

# Apply changes but do not write to disk
python cli.py config update solver.default=sa --no-save

# Reload configuration from disk (discard in‑memory changes)
python cli.py config reload
```

---

### `inspect` – Check rule violations without solving

Evaluate the built‑in rules on a dataset and report violations. Useful for data quality checks before running detection.

```bash
# Inspect a CSV file
python cli.py inspect --type ms1 --input data.csv

# Generate synthetic data and inspect
python cli.py inspect --type dda --n 200 --rate 0.15

# Show only summary (no individual indices)
python cli.py inspect --type proteomics --input data.csv --summary
```

Options:

| Option | Description |
|--------|-------------|
| `--type` | Experiment type (required). |
| `--input` | CSV file (synthetic if omitted). |
| `--delimiter` | CSV separator. |
| `--n`, `--rate`, `--seed` | Synthetic generation parameters. |
| `--summary` | Show only violation counts (no indices). |

---

### `evaluate` – Compute metrics on a saved result

Load a saved `result.json` and compare its detected anomalies against ground truth to compute precision, recall, F1, and removal percentage.

```bash
# Ground truth embedded in the result file
python cli.py evaluate --result results/result_20260101_120000.json

# External ground truth JSON
python cli.py evaluate --result result.json --truth truth.json

# Ground truth provided inline
python cli.py evaluate --result result.json --truth-list 3 17 42
```

Options:

| Option | Description |
|--------|-------------|
| `--result` | Path to the saved result JSON (required). |
| `--truth` | JSON file with ground‑truth indices. |
| `--truth-list` | Space‑separated list of ground‑truth indices. |

---

### Global options

All commands accept:

| Option | Description |
|--------|-------------|
| `--config` | Path to a custom `config.yaml`. |
| `--verbose`, `-v` | Enable debug logging. |

---

## Graphical User Interface (GUI)

The system includes a Gradio-based graphical interface that provides the same capabilities as the CLI in an interactive, visual environment. The GUI is a separate module (`ui/`) that imports and calls the same `AnomalyDetectionBackend` orchestrator used by the CLI. It is designed for:

- **Exploratory analysis** — quickly generate synthetic data, inspect rule violations, and tune parameters.
- **Benchmark visualisation** — view F1 heatmaps, time boxplots, and SA convergence curves without writing code.
- **Configuration management** — edit and reload `config.yaml` at runtime with instant feedback.
- **Result inspection** — load previously saved JSON results and explore anomaly details, violations, and LLM explanations.

### Launching the GUI

```bash
# From the project root
python ui/app.py

# With a public share link (for remote access)
python ui/app.py --share

# On a custom port
python ui/app.py --port 8080
```

The backend singleton is initialised automatically when the GUI starts. All tabs share the same backend instance, so configuration changes made in the Config tab are reflected immediately in the Detection and Benchmark tabs.

### Tab guide

| Tab | Purpose | Key backend methods used |
|-----|---------|--------------------------|
| **Detection** | Run anomaly detection in two modes: **built-in** (using pre‑defined templates, no LLM) or **custom** (upload CSV + description + rules, full LLM pipeline). Results are displayed in a unified right panel with metrics, anomaly tables, rule violations, LLM explanations, and a download button. | `run_basic_experiment`, `run_full_pipeline`, `save_results` |
| **Configuration** | Edit the live configuration (LLM provider, solver hyperparameters, generator defaults). Save persists to `config.yaml`; reload discards in‑memory changes. | `update_config`, `reload_config` |
| **Benchmark** | Run the multi‑solver benchmark across experiment types and anomaly rates. Displays summary table, F1 heatmap, time boxplot, convergence curves, and allows CSV download. | `run_benchmark`, `list_sa_benchmark_configs` |
| **Generation** | Generate synthetic datasets for any experiment type, preview the first 50 rows (with anomaly flags), and export as CSV or JSON (including ground truth). | `generate_experiment_data` |
| **Inspection** | Upload a CSV or generate synthetic data, then inspect which measurements violate which rules – **without** running the solver. Shows per‑rule violation counts and a preview of flagged measurements. | `load_user_data`, `get_experiment_template`, `get_violations_summary` |
| **Results Viewer** | Load a previously saved result JSON (from CLI or GUI) and display its content using the same results panel (metrics, anomaly table, violations, explanations). | None (reads JSON directly) |

All tabs use the safe wrappers from `ui/backend_bridge.py`, which catch and display errors as styled status messages – no Python tracebacks appear in the browser.

---

## Benchmark Solver Configurations

| Config | α | β | γ | Cooling | Notes |
|---|---|---|---|---|---|
| SA-base | 100 | 10 | 1 | 0.995 | Balanced default |
| SA-strict | 200 | 5 | 2 | 0.998 | Prioritizes hard constraints |
| SA-soft | 50 | 50 | 1 | 0.990 | Balances hard and soft equally |
| CSP | — | — | — | — | Exact; instances with n ≤ 100 only |

---

## Output Format

`results/result.json` follows this structure:

```json
{
  "experiment": {
    "name": "...",
    "technique": "DDA",
    "schema": { "fields": { "mz": "float", ... } }
  },
  "anomalies": [3, 17, 42],
  "violations_per_rule": {
    "R1": [3, 17],
    "R2": [42]
  },
  "explanations": {
    "3": "Measurement 3 exhibits a PPM error of 87.4, far exceeding ...",
    "17": "..."
  },
  "solver": "SimulatedAnnealing",
  "iterations": 14823,
  "elapsed_seconds": 1.74
}
```

---

## Dependencies

```
numpy>=1.26
pandas>=2.0
matplotlib>=3.8
seaborn>=0.13
requests>=2.31
anthropic>=0.25
pyyaml>=6.0
gradio>=4.26.0
```

---

## License

This project was developed for academic purposes as part of the Artificial Intelligence and Simulation course. All synthetic data generated by the simulator is fictional and contains no real experimental measurements.
