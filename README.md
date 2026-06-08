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

## Usage

### Analyze an experiment

Prepare three files:

- `data.csv` — the experimental dataset (any column names)
- `description.txt` — a plain-text description of the experiment (technique, instrument, purpose)
- `rules.txt` — quality rules written in natural language (e.g., *"m/z must be between 50 and 1100"*, *"charge state must not exceed 6"*)

Then run:

```bash
python cli.py \
  --input       data.csv \
  --description description.txt \
  --rules       rules.txt \
  --solver      sa
```

Results are saved to `results/result.json`, including detected anomaly indices, per-rule violation counts, and LLM-generated explanations.

To use the exact CSP solver instead:

```bash
python cli.py --input data.csv --description description.txt --rules rules.txt --solver csp
```

### Generate synthetic test instances

```bash
python -c "
from simulation.generator import MassSpecSimulator
sim = MassSpecSimulator()
sim.save_instances(sim.generate_batch())
"
# Instances are written to simulation/instances/
```

### Run the full benchmark

Compares three SA configurations and the CSP solver across all experiment types and anomaly rates (5%, 10%, 20%, 30%), producing evaluation tables and plots:

```bash
python cli.py --benchmark
```

Output files in `results/`:

- `benchmark_results.csv` — raw metrics per solver and instance
- `heatmap_f1.png` — F1 score heatmap: solver × anomaly rate
- `time_boxplot.png` — execution time distribution per solver
- `convergence_*.png` — SA energy convergence curves per experiment type

### Run tests

```bash
python -m pytest tests/ -v
```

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
```

---

## License

This project was developed for academic purposes as part of the Artificial Intelligence and Simulation course. All synthetic data generated by the simulator is fictional and contains no real experimental measurements.
