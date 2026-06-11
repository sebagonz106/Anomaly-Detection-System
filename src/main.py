"""
main.py — Backend orchestrator for the Anomaly Detection System.

This module exposes a single ``AnomalyDetectionBackend`` class that is the
authoritative entry point for every system capability.  It is deliberately
free of any user I/O (no ``print``, no ``input``) so that ``cli.py`` or any
GUI can import it cleanly.

Architecture overview
---------------------

    ┌──────────────────────────────────────────────────────┐
    │             AnomalyDetectionBackend                  │
    │                                                      │
    │  • Experiment registry  (built-in templates / JSON)  │
    │  • Synthetic data generation  (MassSpecSimulator)    │
    │  • User CSV loading                                  │
    │  • Rule-only detection  (no LLM required)            │
    │  • Full LLM pipeline  (context -> rules -> solver)     │
    │  • Benchmark evaluation  (SA configs + CSP)          │
    │  • LLM anomaly explanations                          │
    │  • Configuration management  (config.yaml)           │
    │  • Result persistence  (JSON output)                 │
    │  • Visualisation plots                               │
    └──────────────────────────────────────────────────────┘

Use cases
---------
1.  ``get_available_experiments()``         list built-in experiment types
2.  ``get_experiment_template(type)``       fetch template from examples JSON
3.  ``generate_experiment_data(...)``       synthesize labelled measurements
4.  ``load_user_data(csv_path, ...)``       parse a user-supplied CSV file
5.  ``run_basic_experiment(...)``           detect anomalies WITHOUT the LLM
6.  ``run_full_pipeline(...)``              full LLM -> engine -> solver pipeline
7.  ``run_benchmark(...)``                  evaluate solvers across configurations
8.  ``explain_anomalies(spec, result)``     generate LLM per-anomaly explanations
9.  ``update_config(updates)``              modify config.yaml at runtime
10. ``save_results(result, path)``          persist PipelineResult to JSON
11. ``generate_plots(df, ...)``             produce F1 heatmap, boxplot, curves
12. ``build_experiment_spec(...)``          programmatic ExperimentSpec construction
13. ``get_violations_summary(spec)``        inspect rule violations before/after
14. ``evaluate_result(...)``                compute metrics against ground truth
15. ``reload_config()``                     reload config.yaml from disk

Notes
-----
- LLM-dependent use cases (6, 8) degrade gracefully when the provider
  package is absent: they raise ``LLMUnavailableError`` instead of crashing.
- A ``create_backend()`` factory function is provided at module level for
  one-liner construction from ``cli.py`` or GUI.
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# Standard library
# ─────────────────────────────────────────────────────────────────────────────
import csv
import json
import logging
import time
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# ─────────────────────────────────────────────────────────────────────────────
# Third-party
# ─────────────────────────────────────────────────────────────────────────────
import pandas as pd
import yaml

# ─────────────────────────────────────────────────────────────────────────────
# Path constants
#   main.py lives at  src/main.py.
#   All package-level imports are relative to src/.
# ─────────────────────────────────────────────────────────────────────────────
_SRC_DIR: Path = Path(__file__).parent
_PROJECT_ROOT: Path = _SRC_DIR.parent
_EXAMPLES_PATH: Path = _SRC_DIR / "domain" / "experiment_examples.json"
_DEFAULT_CONFIG_PATH: Path = _PROJECT_ROOT / "config.yaml"
_RESULTS_DIR: Path = _PROJECT_ROOT / "results"

if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log: logging.Logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Domain
# ─────────────────────────────────────────────────────────────────────────────
from domain.models import (
    AnomalyResult,
    ExperimentSchema,
    ExperimentSpec,
    Measurement,
    Rule,
    RuleScope,
    Severity,
)
from domain.generator import MassSpecSimulator

# ─────────────────────────────────────────────────────────────────────────────
# Rules
# ─────────────────────────────────────────────────────────────────────────────
from rules.engine import RuleEngine
from rules.loader import load_rules

# ─────────────────────────────────────────────────────────────────────────────
# Solvers
# ─────────────────────────────────────────────────────────────────────────────
from solvers.factory import get_solver
from solvers.base_solver import AnomalySolver

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
from evaluation.metrics import EvalMetrics, compute_metrics
from evaluation.benchmark import SA_CONFIGS
from evaluation.benchmark import run_benchmark as _core_run_benchmark
from evaluation.plots import (
    ensure_results_dir,
    plot_convergence,
    plot_f1_heatmap,
    plot_time_boxplot,
    summary_table,
)

# ─────────────────────────────────────────────────────────────────────────────
# LLM — optional; graceful degradation when the provider is not installed
# ─────────────────────────────────────────────────────────────────────────────
try:
    from llm.base_agent import LLMAgent
    from llm.factory import get_agent_from_config
    from llm.utils import LLMResponseError, ProviderConnectionError

    _LLM_AVAILABLE: bool = True
except ImportError:
    _LLM_AVAILABLE = False
    log.warning(
        "LLM modules could not be imported.  "
        "run_full_pipeline() and explain_anomalies() will be disabled."
    )


# ═════════════════════════════════════════════════════════════════════════════
# Custom exceptions
# ═════════════════════════════════════════════════════════════════════════════


class BackendError(RuntimeError):
    """Root exception for all ``AnomalyDetectionBackend`` failures."""


class LLMUnavailableError(BackendError):
    """Raised when an LLM-dependent method is called without a working provider."""


class ExperimentNotFoundError(BackendError):
    """Raised when the requested experiment type is absent from the registry."""


class ConfigurationError(BackendError):
    """Raised when a configuration update fails validation."""


class DataLoadError(BackendError):
    """Raised when a CSV or JSON data file cannot be parsed."""


# ═════════════════════════════════════════════════════════════════════════════
# Public result dataclasses
# ═════════════════════════════════════════════════════════════════════════════


@dataclass
class ExperimentTemplate:
    """
    A built-in experiment definition loaded from ``experiment_examples.json``.

    Attributes
    ----------
    experiment_type : str
        Short identifier (``"ms1"``, ``"dda"``, ``"proteomics"``, ``"isotope"``).
    description : str
        Natural-language description of the experiment's purpose and parameters.
    natural_language_rules : list[str]
        Human-readable quality rules that were used as LLM input examples.
    context : dict
        Pre-parsed experiment context compatible with ``ExperimentSchema`` construction.
        Contains keys: ``name``, ``description``, ``technique``, ``schema``.
    rules : list[dict]
        Pre-parsed rule definitions, ready for ``load_rules()``.
    """

    experiment_type: str
    description: str
    natural_language_rules: List[str]
    context: Dict[str, Any]
    rules: List[Dict[str, Any]]


@dataclass
class PipelineResult:
    """
    Consolidated output of a single anomaly detection run.

    Attributes
    ----------
    experiment_spec : ExperimentSpec
        The fully assembled experiment (schema, rules, measurements).
    anomaly_result : AnomalyResult
        Solver output: anomaly indices, cleaned dataset, violations, explanations.
    eval_metrics : EvalMetrics or None
        Precision / recall / F1, populated only when ground truth is available.
    ground_truth : list[int] or None
        True anomaly indices (synthetic datasets only).
    timestamp : str
        ISO-8601 completion time, for result traceability.
    config_snapshot : dict
        Deep copy of the active configuration at run time; aids reproducibility.
    """

    experiment_spec: ExperimentSpec
    anomaly_result: AnomalyResult
    eval_metrics: Optional[EvalMetrics] = None
    ground_truth: Optional[List[int]] = None
    timestamp: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    config_snapshot: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """
    Consolidated output of a benchmark evaluation run.

    Attributes
    ----------
    df : pd.DataFrame
        One row per (instance, solver) pair, with all ``EvalMetrics`` columns.
    cost_histories : dict
        Nested dict ``{instance_key: {solver_name: [cost, ...]}}`` for SA convergence.
    summary : pd.DataFrame
        Mean metrics aggregated by ``(solver, experiment_type)``.
    """

    df: pd.DataFrame
    cost_histories: Dict[str, Dict[str, List[float]]]
    summary: pd.DataFrame


# ═════════════════════════════════════════════════════════════════════════════
# Module-level helpers (not part of the public API)
# ═════════════════════════════════════════════════════════════════════════════


def _deep_merge(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively overlay *updates* onto *base*, returning a new dictionary.

    Nested dicts are merged key-by-key.  Scalar values in *updates* overwrite
    those in *base*.  Neither input is mutated.

    Parameters
    ----------
    base : dict
        Starting configuration.
    updates : dict
        Values to overlay.

    Returns
    -------
    dict
        Merged configuration (deep copy).

    Examples
    --------
    >>> _deep_merge({"a": 1, "b": {"c": 2}}, {"b": {"d": 3}})
    {'a': 1, 'b': {'c': 2, 'd': 3}}
    """
    result: Dict[str, Any] = deepcopy(base)
    for key, value in updates.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _coerce_value(raw: str) -> Any:
    """
    Auto-cast a raw CSV string to ``int``, ``float``, or ``str``.

    Conversion priority: integer -> float -> original string.

    Parameters
    ----------
    raw : str
        Cell value read from the CSV file.

    Returns
    -------
    int | float | str
        The best-matching Python type for the given string.
    """
    stripped = raw.strip()
    try:
        f = float(stripped)
        # Preserve integer semantics when there is no fractional part
        if "." not in stripped and "e" not in stripped.lower() and f == int(f):
            return int(f)
        return f
    except ValueError:
        return stripped


# ═════════════════════════════════════════════════════════════════════════════
# Main backend class
# ═════════════════════════════════════════════════════════════════════════════


class AnomalyDetectionBackend:
    """
    Unified backend for the Anomaly Detection System.

    This class is the single authoritative entry point for every system
    capability.  It is intentionally free of user I/O so that ``cli.py``
    and GUI frontends can import it without side-effects.

    Heavy objects (LLM agent, solver) are lazily initialised on first
    access and automatically invalidated whenever ``update_config()``
    is called.

    Parameters
    ----------
    config_path : str or Path, optional
        Path to the YAML configuration file.
        Defaults to ``<project_root>/config.yaml``.

    Examples
    --------
    >>> backend = AnomalyDetectionBackend()
    >>> names = backend.get_available_experiments()
    >>> meas, gt = backend.generate_experiment_data("ms1", n=200)
    >>> result = backend.run_basic_experiment("ms1", meas, ground_truth=gt)
    >>> backend.save_results(result)
    """

    # Experiment types that the built-in generator supports
    SUPPORTED_EXPERIMENT_TYPES: Tuple[str, ...] = (
        "ms1",
        "dda",
        "proteomics",
        "isotope",
    )

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(
        self,
        config_path: Union[str, Path] = _DEFAULT_CONFIG_PATH,
    ) -> None:
        self._config_path: Path = Path(config_path)
        self._config: Dict[str, Any] = self._load_config_from_disk()

        # Always-available utilities
        self._engine: RuleEngine = RuleEngine()
        seed = self._config.get("generator", {}).get("seed", 16)
        self._simulator: MassSpecSimulator = MassSpecSimulator(seed=seed)

        # Lazily initialised on first access; reset by update_config()
        self._agent: Optional["LLMAgent"] = None
        self._solver: Optional[AnomalySolver] = None

        log.info(
            "AnomalyDetectionBackend ready  (config: %s)",
            self._config_path,
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def agent(self) -> "LLMAgent":
        """
        LLM agent instance, constructed lazily from the active configuration.

        Raises
        ------
        LLMUnavailableError
            If LLM provider packages are not installed.
        """
        if not _LLM_AVAILABLE:
            raise LLMUnavailableError(
                "LLM modules are not installed.  "
                "Install the provider package (anthropic / openai / ollama)."
            )
        if self._agent is None:
            log.info("Initialising LLM agent from config …")

            try:
                self._agent = get_agent_from_config(self._config_path)
            except Exception as e:
                raise LLMUnavailableError(
                    f"Error while loading LLM from configuration: {str(e)}."
                )
            
        return self._agent

    @property
    def solver(self) -> AnomalySolver:
        """
        Default solver instance, constructed lazily from the active configuration.

        The solver type is determined by ``config["solver"]["default"]``
        (``"sa"``, ``"csp"``, or ``"hybrid"``).
        """
        if self._solver is None:
            name: str = self._config.get("solver", {}).get("default", "hybrid")
            log.info("Initialising '%s' solver from config ...", name)
            self._solver = get_solver(name=name, config_path=self._config_path)
        return self._solver

    @property
    def engine(self) -> RuleEngine:
        """Shared ``RuleEngine`` instance (stateless, always safe to reuse)."""
        return self._engine

    @property
    def config(self) -> Dict[str, Any]:
        """Deep copy of the active configuration (safe for external inspection)."""
        return deepcopy(self._config)

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 1 — List available experiment templates
    # ══════════════════════════════════════════════════════════════════════════

    def get_available_experiments(self) -> List[str]:
        """
        Return the experiment type identifiers present in ``experiment_examples.json``.

        Returns
        -------
        list[str]
            Sorted list of type strings (e.g. ``["dda", "isotope", "ms1", "proteomics"]``).

        Examples
        --------
        >>> backend.get_available_experiments()
        ['dda', 'isotope', 'ms1', 'proteomics']
        """
        return sorted(t.experiment_type for t in self._load_examples())

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 2 — Fetch a specific experiment template
    # ══════════════════════════════════════════════════════════════════════════

    def get_experiment_template(self, experiment_type: str) -> ExperimentTemplate:
        """
        Retrieve the built-in template for a given experiment type.

        Parameters
        ----------
        experiment_type : str
            One of the identifiers returned by ``get_available_experiments()``.

        Returns
        -------
        ExperimentTemplate
            Template with description, pre-parsed context, and rule definitions.

        Raises
        ------
        ExperimentNotFoundError
            If the requested type has no entry in the examples file.
        """
        registry: Dict[str, ExperimentTemplate] = {
            t.experiment_type: t for t in self._load_examples()
        }
        if experiment_type not in registry:
            raise ExperimentNotFoundError(
                f"No template for '{experiment_type}'.  "
                f"Available: {sorted(registry)}"
            )
        return registry[experiment_type]

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 3 — Generate synthetic measurement data
    # ══════════════════════════════════════════════════════════════════════════

    def generate_experiment_data(
        self,
        experiment_type: str,
        n: Optional[int] = None,
        anomaly_rate: Optional[float] = None,
        seed: Optional[int] = None,
        inject_global: bool = False,
        global_anomaly_rate: Optional[float] = None,
    ) -> Tuple[List[Measurement], List[int]]:
        """
        Generate synthetic measurements with injected anomalies.

        A fresh ``MassSpecSimulator`` is used when *seed* differs from the
        backend's configured seed, preserving call-level reproducibility.

        Parameters
        ----------
        experiment_type : str
            Target type: ``"ms1"``, ``"dda"``, ``"proteomics"``, or ``"isotope"``.
        n : int, optional
            Dataset size.  Type-specific defaults apply when omitted
            (ms1 -> 150, dda -> 200, proteomics -> 50 proteins, isotope -> 30 compounds).
        anomaly_rate : float
            Fraction of measurements to inject with anomalies (default ``0.10``).
        seed : int, optional
            RNG seed for reproducibility; falls back to ``config["seed"]``.
        inject_global : bool
            Also inject global / group-scope anomalies after individual ones.
        global_anomaly_rate : float, optional
            Injection rate for global anomalies; defaults to ``anomaly_rate``.

        Returns
        -------
        measurements : list[Measurement]
            Generated data points.
        ground_truth : list[int]
            Indices of the intentionally injected anomalies.

        Raises
        ------
        ExperimentNotFoundError
            If ``experiment_type`` is not in ``SUPPORTED_EXPERIMENT_TYPES``.
        """
        if experiment_type not in self.SUPPORTED_EXPERIMENT_TYPES:
            raise ExperimentNotFoundError(
                f"Generator does not support '{experiment_type}'.  "
                f"Supported: {list(self.SUPPORTED_EXPERIMENT_TYPES)}"
            )

        generator_config = self._config.get("generator", {})
        config_seed = generator_config.get("seed", 16)
        effective_seed: int = (
            seed if seed is not None else config_seed
        )
        # Reuse the shared simulator unless a different seed was requested
        sim: MassSpecSimulator = (
            self._simulator
            if effective_seed == config_seed
            else MassSpecSimulator(seed=effective_seed)
        )

        anomaly_rate = anomaly_rate or generator_config.get("individual_anomaly_rate", 0.25)

        common: Dict[str, Any] = {
            "anomaly_rate": anomaly_rate,
            "inject_global": inject_global,
            "global_anomaly_rate": global_anomaly_rate or generator_config.get("global_anomaly_rate", 0.2),
        }

        log.info(
            "Generating '%s' data  (n=%s, anomaly_rate=%.0f%%, seed=%d).",
            experiment_type,
            n or "default",
            anomaly_rate * 100 if anomaly_rate else 25.0,
            effective_seed,
        )

        if experiment_type == "ms1":
            return sim.generate_ms1(n=n or 150, **common)
        elif experiment_type == "dda":
            return sim.generate_dda(n=n or 200, **common)
        elif experiment_type == "proteomics":
            return sim.generate_proteomics(n_proteins=n or 50, **common)
        else:  # isotope
            return sim.generate_isotope_pattern(n_compounds=n or 30, **common)

    def generate_batch(
        self,
        experiment_types: Optional[List[str]] = None,
        anomaly_rates: Optional[List[float]] = None,
        inject_global: bool = True,
        seed: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate a full cross-product batch of experiment types x anomaly rates.

        Thin wrapper around ``MassSpecSimulator.generate_batch()`` that
        respects the backend's configured seed unless overridden.

        Parameters
        ----------
        experiment_types : list[str], optional
            Subset of ``SUPPORTED_EXPERIMENT_TYPES``; defaults to all four.
        anomaly_rates : list[float], optional
            Rates to sweep; defaults to ``[0.05, 0.10, 0.20, 0.30]``.
        inject_global : bool
            Inject global / group anomalies in addition to individual ones.
        seed : int, optional
            Override the backend's default seed for this batch.

        Returns
        -------
        list[dict]
            Each element contains ``experiment_type``, ``anomaly_rate``,
            ``measurements``, and ``ground_truth``.
        """
        config_seed = self._config.get("generator", {}).get("seed", 16)
        effective_seed = seed if seed is not None else config_seed
        sim = (
            self._simulator
            if effective_seed == config_seed
            else MassSpecSimulator(seed=effective_seed)
        )
        return sim.generate_batch(
            experiment_types=experiment_types,
            anomaly_rates=anomaly_rates,
            inject_global=inject_global,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 4 — Load user-supplied CSV data
    # ══════════════════════════════════════════════════════════════════════════

    def load_user_data(
        self,
        csv_path: Union[str, Path],
        delimiter: str = ",",
    ) -> List[Measurement]:
        """
        Parse a user-supplied CSV file into ``Measurement`` objects.

        The first row is treated as the header.  Numeric cells are
        auto-cast to ``int`` or ``float``; all other cells remain ``str``.

        Parameters
        ----------
        csv_path : str or Path
            Path to the CSV file.
        delimiter : str
            Column separator character (default ``","``).

        Returns
        -------
        list[Measurement]
            Parsed measurements; ``index`` equals the row position (0-based).

        Raises
        ------
        FileNotFoundError
            If *csv_path* does not exist.
        DataLoadError
            If the file is empty or has no columns.
        """
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        measurements: List[Measurement] = []
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            if not reader.fieldnames:
                raise DataLoadError(f"CSV has no columns: {path}")
            for i, row in enumerate(reader):
                fields = {k: _coerce_value(v) for k, v in row.items() if k}
                measurements.append(
                    Measurement(index=i, fields=fields, raw_row=dict(row))
                )

        if not measurements:
            raise DataLoadError(f"CSV file is empty: {path}")

        log.info("Loaded %d measurements from '%s'.", len(measurements), path.name)
        return measurements

    def load_instance_from_json(
        self, json_path: Union[str, Path]
    ) -> Tuple[List[Measurement], List[int]]:
        """
        Re-load a benchmark instance written by ``MassSpecSimulator.save_instances()``.

        Parameters
        ----------
        json_path : str or Path
            Path to the instance JSON file.

        Returns
        -------
        measurements : list[Measurement]
        ground_truth : list[int]
            True anomaly indices stored in the file.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        DataLoadError
            If the JSON structure is unexpected.
        """
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"Instance file not found: {path}")

        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)

        if "measurements" not in data:
            raise DataLoadError(
                f"Missing 'measurements' key in instance file: {path}"
            )

        measurements: List[Measurement] = [
            Measurement(
                index=entry["index"],
                fields=entry["fields"],
                raw_row=entry.get("raw_row", {}),
            )
            for entry in data["measurements"]
        ]
        ground_truth: List[int] = data.get("ground_truth", [])

        log.info(
            "Loaded instance from '%s': %d measurements, %d ground-truth anomalies.",
            path.name,
            len(measurements),
            len(ground_truth),
        )
        return measurements, ground_truth

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 5 — Detect anomalies WITHOUT the LLM (built-in rules)
    # ══════════════════════════════════════════════════════════════════════════

    def run_basic_experiment(
        self,
        experiment_type: Optional[str],
        measurements: Optional[List[Measurement]] = None,
        solver_name: Optional[str] = None,
        ground_truth: Optional[List[int]] = None,
        n: Optional[int] = None,
        anomaly_rate: float = 0.10,
        seed: Optional[int] = None,
        inject_global: bool = False,
        explain: bool = False,
    ) -> PipelineResult:
        """
        Run anomaly detection using a built-in experiment template — no LLM required.

        The pre-parsed schema and rules from ``experiment_examples.json`` are
        used directly, bypassing both LLM pipeline steps.  If *measurements*
        are not supplied, a synthetic dataset is generated automatically.

        Parameters
        ----------
        experiment_type : str, optional
            Built-in type identifier (``"ms1"``, ``"dda"``, ``"proteomics"``,
            ``"isotope"``). When None raises ExperimentNotFoundError
        measurements : list[Measurement], optional
            Pre-loaded data to analyse.  When ``None``, synthetic data is
            generated using *n*, *anomaly_rate*, and *seed*.
        solver_name : str, optional
            Override the configured default solver (``"sa"``, ``"csp"``,
            ``"hybrid"``).
        ground_truth : list[int], optional
            True anomaly indices; enables precision / recall / F1 computation.
            Populated automatically when data is synthetically generated.
        n : int, optional
            Synthetic dataset size (ignored when *measurements* is provided).
        anomaly_rate : float
            Anomaly injection rate for synthetic generation (default ``0.10``).
        seed : int, optional
            RNG seed for reproducible synthetic generation.
        inject_global : bool
            Inject global/group anomalies during synthetic generation.
        explain : bool
            Use LLM for explaining found anomalies in natural language.

        Returns
        -------
        PipelineResult
            Fully populated result including the ``ExperimentSpec``,
            ``AnomalyResult``, and optional ``EvalMetrics``.
        """
        if experiment_type is None:
            raise ExperimentNotFoundError("No experiment type provided")
        
        template = self.get_experiment_template(experiment_type)

        # Auto-generate data when none is provided
        if measurements is None:
            measurements, ground_truth = self.generate_experiment_data(
                experiment_type,
                n=n,
                anomaly_rate=anomaly_rate,
                seed=seed,
                inject_global=inject_global,
            )
            log.info(
                "Auto-generated %d measurements (%d ground-truth anomalies).",
                len(measurements),
                len(ground_truth or []),
            )

        # Assemble the specification from the built-in template
        spec = self._build_spec_from_template(template, measurements)

        # Solve
        active_solver = self._resolve_solver(solver_name)
        log.info(
            "Solving with '%s' on %d measurements …",
            active_solver.__class__.__name__,
            len(measurements),
        )
        t0 = time.perf_counter()
        result = active_solver.solve(spec)
        result.elapsed_seconds = time.perf_counter() - t0

        log.info(
            "Detection complete: %d anomalies found in %.2f s.",
            len(result.anomalies),
            result.elapsed_seconds,
        )

        if explain and result.anomalies:
            log.info("Explaining %d anomalies via LLM …", len(result.anomalies))
            self._require_llm()
            result = self.explain_anomalies(spec, result)

        metrics = self._compute_optional_metrics(result, ground_truth, len(measurements), spec.rules)

        return PipelineResult(
            experiment_spec=spec,
            anomaly_result=result,
            eval_metrics=metrics,
            ground_truth=ground_truth,
            config_snapshot=self.config,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 6 — Full LLM pipeline
    # ══════════════════════════════════════════════════════════════════════════

    def run_full_pipeline(
        self,
        description: str,
        rules_text: str,
        measurements: Optional[List[Measurement]] = None,
        csv_path: Optional[Union[str, Path]] = None,
        solver_name: Optional[str] = None,
        experiment_type: Optional[str] = None,
        ground_truth: Optional[List[int]] = None,
        n: Optional[int] = None,
        anomaly_rate: float = 0.10,
        seed: Optional[int] = None,
        inject_global: bool = False,
        explain: bool = True,
        csv_delimiter: str = ",",
    ) -> PipelineResult:
        """
        Execute the complete three-step LLM -> Rule Engine -> Solver pipeline.

        **Step A — Context extraction**: the LLM infers the experiment name,
        scientific technique, and data schema from *description* and column names.

        **Step B — Rule formalization**: the LLM converts plain-English rules
        from *rules_text* into structured ``Rule`` objects, referencing the
        schema fields discovered in Step A.

        **Step C — Solve + explain**: the chosen solver finds the minimal
        anomalous set; the LLM optionally produces a natural-language
        explanation for each detected anomaly.

        Parameters
        ----------
        description : str
            Natural-language description of the experiment (technique, purpose,
            instrument settings, expected value ranges).
        rules_text : str
            Quality rules in plain English, one per line or as a paragraph.
        measurements : list[Measurement], optional
            Pre-loaded data.  Supply either this *or* *csv_path*.
        csv_path : str or Path, optional
            Path to a CSV file loaded when *measurements* is ``None``.
        solver_name : str, optional
            Override the configured default solver.
        experiment_type : Optional[str]
            Built-in type identifier (``"ms1"``, ``"dda"``, ``"proteomics"``,
            ``"isotope"``) used in generating data.
        ground_truth : list[int], optional
            True anomaly indices for evaluation on synthetic datasets.
        n : int, optional
            Synthetic dataset size (ignored when *measurements* is provided).
        anomaly_rate : float
            Anomaly injection rate for synthetic generation (default ``0.10``).
        seed : int, optional
            RNG seed for reproducible synthetic generation.
        inject_global : bool
            Inject global/group anomalies during synthetic generation.
        explain : bool
            Whether to call the LLM to explain each detected anomaly
            (default ``True``).
        csv_delimiter : str
            Column separator used when loading *csv_path*.

        Returns
        -------
        PipelineResult
            Fully populated result with LLM-inferred schema, formalized rules,
            solver output, and optional per-anomaly explanations.

        Raises
        ------
        LLMUnavailableError
            If LLM provider packages are not installed.
        ValueError
            If neither *measurements* nor *csv_path* is provided.
        """
        self._require_llm()

        # ── Resolve data source ───────────────────────────────────────────────
        if measurements is None:
            if csv_path is None:
                if experiment_type and experiment_type.strip().lower() in ["ms1", "dda", "proteomics", "isotope"]:
                    measurements, ground_truth = self.generate_experiment_data(
                        experiment_type,
                        n=n,
                        anomaly_rate=anomaly_rate,
                        seed=seed,
                        inject_global=inject_global,
                    )
                    log.info(
                        "Auto-generated %d measurements (%d ground-truth anomalies).",
                        len(measurements),
                        len(ground_truth or []),
                    )
                else:
                    raise ValueError(
                        "Provide either 'measurements', 'csv_path' or correct generation information."
                    )
            else:
                measurements = self.load_user_data(csv_path, delimiter=csv_delimiter)

        column_names: List[str] = (
            list(measurements[0].fields.keys()) if measurements else []
        )
        # Use the first five rows as a representative sample for the LLM
        sample_rows: List[Dict[str, Any]] = [m.fields for m in measurements[:5]]

        # ── Step A: Context extraction ────────────────────────────────────────
        log.info("Step A — Extracting experiment context via LLM …")
        context: Dict[str, Any] = self.agent.parse_experiment_context(
            user_description=description,
            column_names=column_names,
            sample_rows=sample_rows,
        )
        schema: ExperimentSchema = self._context_to_schema(context)
        technique: str = context.get("technique", "unknown")
        log.info("Inferred technique: '%s'.", technique)

        # ── Step B: Rule formalization ────────────────────────────────────────
        log.info("Step B — Formalizing %d rules via LLM …", rules_text.count("\n") + 1)
        rules_dicts: List[Dict[str, Any]] = self.agent.parse_rules(
            user_rules_text=rules_text,
            schema=schema,
            technique=technique,
        )
        rules: List[Rule] = load_rules(rules_dicts)
        log.info("Formalized %d rules.", len(rules))

        # ── Assemble ExperimentSpec ───────────────────────────────────────────
        spec = ExperimentSpec(
            name=context.get("name", "User Experiment"),
            description=context.get("description", description),
            technique=technique,
            schema=schema,
            measurements=measurements,
            rules=rules,
            raw_input=description,
        )

        # ── Step C-1: Solve ───────────────────────────────────────────────────
        active_solver = self._resolve_solver(solver_name)
        log.info(
            "Solving with '%s' on %d measurements …",
            active_solver.__class__.__name__,
            len(measurements),
        )
        t0 = time.perf_counter()
        result = active_solver.solve(spec)
        result.elapsed_seconds = time.perf_counter() - t0

        log.info(
            "Detection complete: %d anomalies in %.2f s.",
            len(result.anomalies),
            result.elapsed_seconds,
        )

        # ── Step C-2: Explain (optional) ──────────────────────────────────────
        if explain and result.anomalies:
            log.info("Step C — Explaining %d anomalies via LLM …", len(result.anomalies))
            result = self.explain_anomalies(spec, result)

        metrics = self._compute_optional_metrics(
            result, ground_truth, len(measurements), spec.rules
        )

        return PipelineResult(
            experiment_spec=spec,
            anomaly_result=result,
            eval_metrics=metrics,
            ground_truth=ground_truth,
            config_snapshot=self.config,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 7 — Benchmark evaluation
    # ══════════════════════════════════════════════════════════════════════════

    def run_benchmark(
        self,
        experiment_types: Optional[List[str]] = None,
        anomaly_rates: Optional[List[float]] = None,
        inject_global: bool = True,
        custom_instances: Optional[List[Dict[str, Any]]] = None,
        custom_rules_per_type: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        include_csp: bool = True,
        small_threshold: int = 40,
        max_csp_removals: int = 20,
        use_hybrid_solver: bool = True,
        hybrid_time_limit_csp: float = 25.0,
        save_csv: bool = True,
        generate_plots: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> BenchmarkResult:
        """
        Evaluate solver configurations across experiment types and anomaly rates.

        **Built-in mode** (default): synthetic instances are generated for the
        requested types and rates; built-in rules from the examples file are used.

        **Custom mode**: caller supplies *custom_instances* and/or
        *custom_rules_per_type* to benchmark against user-defined data and rules.

        Parameters
        ----------
        experiment_types : list[str], optional
            Subset of ``SUPPORTED_EXPERIMENT_TYPES``; defaults to all four.
        anomaly_rates : list[float], optional
            Injection rates to sweep; defaults to ``[0.05, 0.10, 0.20, 0.30]``.
        inject_global : bool
            Inject global / group-scope anomalies during generation.
        custom_instances : list[dict], optional
            Pre-built instances that override the generator.  Each dict must
            contain ``experiment_type``, ``anomaly_rate``,
            ``measurements``, and ``ground_truth``.
        custom_rules_per_type : dict, optional
            Maps experiment type -> list of rule dicts, overriding built-in rules.
        include_csp : bool
            Whether to run the exact CSP solver on small instances.
        small_threshold : int
            Maximum dataset size eligible for CSP evaluation.
        max_csp_removals : int
            Search depth limit for the CSP solver.
        save_csv : bool
            Persist raw metrics to ``<output_dir>/benchmark_results.csv``.
        generate_plots : bool
            Produce F1 heatmap, time boxplot, and SA convergence plots.
        output_dir : str or Path, optional
            Target directory; defaults to ``<project_root>/results/``.

        Returns
        -------
        BenchmarkResult
            DataFrame with per-record metrics, cost histories, and summary table.
        """
        out_dir = Path(output_dir) if output_dir else _RESULTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        # ── Prepare instances ─────────────────────────────────────────────────
        if custom_instances is not None:
            instances = custom_instances
            log.info("Benchmark: using %d custom instances.", len(instances))
        else:
            if experiment_types is not None and anomaly_rates is not None:
                types = experiment_types
                rates = anomaly_rates
            else:
                types = list(self.SUPPORTED_EXPERIMENT_TYPES)
                rates = [0.05, 0.10, 0.20, 0.30]
            log.info(
                "Benchmark: generating instances  (types=%s, rates=%s).",
                types,
                rates,
            )
            instances = self._simulator.generate_batch(
                experiment_types=types,
                anomaly_rates=rates,
                inject_global=inject_global,
            )

        # ── Prepare rules ─────────────────────────────────────────────────────
        rules_per_type: Dict[str, List[Dict[str, Any]]] = (
            custom_rules_per_type
            if custom_rules_per_type is not None
            else self._load_rules_per_type()
        )

        # ── Core benchmark run ─────────────────────────────────────────────────
        log.info("Running benchmark on %d instances …", len(instances))
        df, cost_histories = _core_run_benchmark(
            instances=instances,
            rules_per_type=rules_per_type,
            include_csp_for_small=include_csp,
            small_threshold=small_threshold,
            max_csp_removals=max_csp_removals,
            use_hybrid_solver=use_hybrid_solver,
            hybrid_time_limit_csp=hybrid_time_limit_csp,
        )

        smry = summary_table(df) if not df.empty else pd.DataFrame()

        # ── Persist CSV ───────────────────────────────────────────────────────
        if save_csv and not df.empty:
            csv_out = out_dir / "benchmark_results.csv"
            df.to_csv(csv_out, index=False)
            log.info("Benchmark CSV -> '%s'.", csv_out)

        # ── Produce plots ─────────────────────────────────────────────────────
        if generate_plots and not df.empty:
            self.generate_plots(df=df, cost_histories=cost_histories, output_dir=out_dir)

        n_solvers = df["solver"].nunique() if not df.empty else 0
        log.info(
            "Benchmark complete: %d records across %d solver(s).",
            len(df),
            n_solvers,
        )

        return BenchmarkResult(df=df, cost_histories=cost_histories, summary=smry)

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 8 — Generate LLM explanations for anomalies
    # ══════════════════════════════════════════════════════════════════════════

    def explain_anomalies(
        self,
        spec: ExperimentSpec,
        result: AnomalyResult,
    ) -> AnomalyResult:
        """
        Populate ``result.explanations`` with LLM-generated scientific text.

        For each anomaly the method identifies which rules were violated and
        calls ``agent.explain_anomaly()``.  A new ``AnomalyResult`` with the
        ``explanations`` dict populated is returned; the original is unchanged.

        Parameters
        ----------
        spec : ExperimentSpec
            The experiment that produced the anomalies (needed for technique
            and rule details).
        result : AnomalyResult
            Solver output containing ``anomalies`` and ``violations_per_rule``.

        Returns
        -------
        AnomalyResult
            Copy of *result* with the ``explanations`` dict populated.

        Raises
        ------
        LLMUnavailableError
            If LLM provider packages are not installed.
        """
        self._require_llm()

        if not result.anomalies:
            log.info("No anomalies to explain; skipping LLM call.")
            return result

        # Build a reverse map: measurement_index -> [Rule, ...]
        violations_by_index: Dict[int, List[Rule]] = {}
        rule_by_id: Dict[str, Rule] = {r.id: r for r in spec.rules}
        for rule_id, indices in result.violations_per_rule.items():
            rule = rule_by_id.get(rule_id)
            if rule is None:
                continue
            for idx in indices:
                violations_by_index.setdefault(idx, []).append(rule)

        # Fast lookup of Measurement objects by their logical index
        meas_by_index: Dict[int, Measurement] = {
            m.index: m for m in spec.measurements
        }

        explanations: Dict[int, str] = dict(result.explanations)

        for anomaly_index in result.anomalies:
            if anomaly_index in explanations:
                continue  # already explained in a previous call

            measurement = meas_by_index.get(anomaly_index)
            if measurement is None:
                log.warning("Anomaly index %d not found in measurements.", anomaly_index)
                continue

            violated_rules = violations_by_index.get(anomaly_index, [])

            try:
                text = self.agent.explain_anomaly(
                    measurement=measurement,
                    violated_rules=violated_rules,
                    technique=spec.technique,
                )
                explanations[anomaly_index] = text
                log.debug("Explained anomaly %d.", anomaly_index)
            except Exception as exc: # best-effort; log and continue
                log.warning(
                    "LLM explanation failed for index %d: %s", anomaly_index, exc
                )
                explanations[anomaly_index] = f"[Explanation unavailable: {exc}]"

        log.info("Generated %d anomaly explanation(s).", len(explanations))

        # Return a new AnomalyResult with explanations filled in
        return AnomalyResult(
            anomalies=result.anomalies,
            clean_dataset=result.clean_dataset,
            violations_per_rule=result.violations_per_rule,
            explanations=explanations,
            solver_used=result.solver_used,
            iterations=result.iterations,
            cost_history=result.cost_history,
            elapsed_seconds=result.elapsed_seconds,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 9 — Runtime configuration management
    # ══════════════════════════════════════════════════════════════════════════

    def update_config(
        self,
        updates: Dict[str, Any],
        save_to_disk: bool = True,
    ) -> Dict[str, Any]:
        """
        Deep-merge *updates* into the active configuration and propagate changes.

        Cached solver and LLM agent are invalidated so they are re-constructed
        from the new configuration on their next access.

        Parameters
        ----------
        updates : dict
            Nested dict of keys and values to change.  For example::

                backend.update_config({
                    "solver": {"default": "hybrid"},
                    "llm": {"params": {"model": "llama3.1"}},
                })

        save_to_disk : bool
            Whether to write the merged configuration back to ``config.yaml``
            (default ``True``).

        Returns
        -------
        dict
            A deep copy of the fully merged configuration.

        Raises
        ------
        ConfigurationError
            If the resulting configuration fails structural validation.

        Examples
        --------
        >>> backend.update_config({"solver": {"default": "csp"}})
        >>> # The next call to backend.solver will now create a CSP solver.
        """
        merged = _deep_merge(self._config, updates)
        self._validate_config(merged)

        self._config = merged

        # Invalidate lazily-created objects so they pick up the new settings
        self._agent = None
        self._solver = None
        self._simulator = MassSpecSimulator(seed=merged.get("generator", {}).get("seed", 16))

        log.info("Configuration updated: top-level keys changed = %s.", list(updates))

        if save_to_disk:
            self._save_config_to_disk(merged)
            log.info("Configuration persisted to '%s'.", self._config_path)

        return self.config  # deep copy via property

    def reload_config(self) -> Dict[str, Any]:
        """
        Reload the configuration from ``config.yaml`` on disk, discarding any
        in-memory changes that have not been saved.

        Cached solver and LLM agent are invalidated.

        Returns
        -------
        dict
            A deep copy of the freshly loaded configuration.
        """
        self._config = self._load_config_from_disk()
        self._agent = None
        self._solver = None
        self._simulator = MassSpecSimulator(seed=self._config.get("generator", {}).get("seed", 16))
        log.info("Configuration reloaded from '%s'.", self._config_path)
        return self.config

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 10 — Persist results to JSON
    # ══════════════════════════════════════════════════════════════════════════

    def save_results(
        self,
        pipeline_result: PipelineResult,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Serialise a ``PipelineResult`` to a JSON file.

        The output follows the schema documented in the project README::

            {
              "experiment": { "name", "technique", "description", "schema",
                              "n_measurements", "n_rules" },
              "anomalies":  [...],
              "violations_per_rule": { rule_id: [indices] },
              "explanations": { "index": "text" },
              "solver":  "...",
              "iterations": ...,
              "elapsed_seconds": ...,
              "eval_metrics": { ... } | null,
              "ground_truth": [...] | null,
              "timestamp": "...",
              "config": { ... }
            }

        Parameters
        ----------
        pipeline_result : PipelineResult
            Result to persist.
        output_path : str or Path, optional
            Target file path.  Defaults to
            ``<project_root>/results/result_<YYYYMMDD_HHMMSS>.json``.

        Returns
        -------
        Path
            Absolute path of the written file.
        """
        _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        if output_path is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = _RESULTS_DIR / f"result_{ts}.json"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        spec = pipeline_result.experiment_spec
        result = pipeline_result.anomaly_result
        metrics = pipeline_result.eval_metrics

        payload: Dict[str, Any] = {
            "experiment": {
                "name": spec.name,
                "technique": spec.technique,
                "description": spec.description,
                "schema": {
                    "fields": spec.schema.fields,
                    "key_field": spec.schema.key_field,
                    "group_field": spec.schema.group_field,
                    "ordered_by": spec.schema.ordered_by,
                },
                "n_measurements": len(spec.measurements),
                "n_rules": len(spec.rules),
            },
            "anomalies": result.anomalies,
            "violations_per_rule": result.violations_per_rule,
            # JSON keys must be strings; convert int indices
            "explanations": {str(k): v for k, v in result.explanations.items()},
            "solver": result.solver_used,
            "iterations": result.iterations,
            "elapsed_seconds": result.elapsed_seconds,
            "eval_metrics": asdict(metrics) if metrics is not None else None,
            "ground_truth": pipeline_result.ground_truth,
            "timestamp": pipeline_result.timestamp,
            "config": pipeline_result.config_snapshot,
        }

        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)

        log.info("Results saved -> '%s'.", output_path)
        return output_path.resolve()

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 11 — Produce visualisation plots
    # ══════════════════════════════════════════════════════════════════════════

    def generate_plots(
        self,
        df: pd.DataFrame,
        cost_histories: Optional[Dict[str, Dict[str, List[float]]]] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> List[Path]:
        """
        Generate all benchmark visualisation artefacts.

        Produces: F1 heatmap, execution-time boxplot, and per-instance SA
        convergence curves (when *cost_histories* is supplied).

        Parameters
        ----------
        df : pd.DataFrame
            Benchmark results as returned by ``run_benchmark()``.
        cost_histories : dict, optional
            Nested dict ``{instance_key: {solver_name: [energy, ...]}}``.
            Convergence plots are skipped when this is ``None``.
        output_dir : str or Path, optional
            Output directory; defaults to ``<project_root>/results/``.

        Returns
        -------
        list[Path]
            Absolute paths of all generated image files.
        """
        out_dir = Path(output_dir) if output_dir else _RESULTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        generated: List[Path] = []

        if df.empty:
            log.warning("Cannot generate plots: benchmark DataFrame is empty.")
            return generated

        # ── F1 heatmap ────────────────────────────────────────────────────────
        heatmap_path = out_dir / "heatmap_f1.png"
        plot_f1_heatmap(df, save_path=str(heatmap_path))
        generated.append(heatmap_path)
        log.info("F1 heatmap -> '%s'.", heatmap_path)

        # ── Time boxplot ──────────────────────────────────────────────────────
        boxplot_path = out_dir / "time_boxplot.png"
        plot_time_boxplot(df, save_path=str(boxplot_path))
        generated.append(boxplot_path)
        log.info("Time boxplot -> '%s'.", boxplot_path)

        # ── SA convergence curves ─────────────────────────────────────────────
        if cost_histories:
            for inst_key, histories in cost_histories.items():
                # Replace spaces with underscores to make safe filenames
                safe_key = inst_key.replace(" ", "_")
                conv_path = out_dir / f"convergence_{safe_key}.png"
                plot_convergence(
                    cost_histories=histories,
                    title=inst_key,
                    save_path=str(conv_path),
                )
                generated.append(conv_path)
            log.info("Generated %d convergence curve(s).", len(cost_histories))
        else:
            log.info(
                "No cost histories provided — convergence plots skipped."
            )

        return [p.resolve() for p in generated]

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 12 — Programmatic ExperimentSpec construction
    # ══════════════════════════════════════════════════════════════════════════

    def build_experiment_spec(
        self,
        name: str,
        description: str,
        technique: str,
        measurements: List[Measurement],
        rules_dicts: List[Dict[str, Any]],
        schema_fields: Optional[Dict[str, str]] = None,
        key_field: Optional[str] = None,
        group_field: Optional[str] = None,
        ordered_by: Optional[str] = None,
    ) -> ExperimentSpec:
        """
        Construct an ``ExperimentSpec`` programmatically without any LLM call.

        This lowest-level entry point is intended for scripts, tests, or GUI
        forms where the user fills in all fields directly.

        Parameters
        ----------
        name : str
            Human-readable experiment name.
        description : str
            Textual experiment description.
        technique : str
            Scientific technique label (e.g. ``"MS1"``, ``"DDA"``).
        measurements : list[Measurement]
            Dataset to analyse.
        rules_dicts : list[dict]
            Rule definitions in JSON-dict format; consumed by ``load_rules()``.
        schema_fields : dict, optional
            ``{field_name: type_string}`` mapping.  Inferred from the first
            measurement when omitted.
        key_field, group_field, ordered_by : str, optional
            Optional schema metadata fields.

        Returns
        -------
        ExperimentSpec
            Ready-to-use experiment specification.
        """
        if schema_fields is None:
            schema_fields = self._infer_schema_fields(measurements)

        schema = ExperimentSchema(
            fields=schema_fields,
            key_field=key_field,
            group_field=group_field,
            ordered_by=ordered_by,
        )
        rules = load_rules(rules_dicts)

        return ExperimentSpec(
            name=name,
            description=description,
            technique=technique,
            schema=schema,
            measurements=measurements,
            rules=rules,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 13 — Inspect rule violations
    # ══════════════════════════════════════════════════════════════════════════

    def get_violations_summary(
        self,
        spec: ExperimentSpec,
        measurements: Optional[List[Measurement]] = None,
    ) -> Dict[str, List[int]]:
        """
        Return a per-rule violation map for the given (or default) dataset.

        Useful for inspecting data quality before or after solving.

        Parameters
        ----------
        spec : ExperimentSpec
            Experiment specification holding the rules.
        measurements : list[Measurement], optional
            Dataset to evaluate.  Defaults to ``spec.measurements``.

        Returns
        -------
        dict[str, list[int]]
            Mapping from rule ID -> list of violating measurement indices.
        """
        data = measurements if measurements is not None else spec.measurements
        return self._engine.all_violations(spec.rules, data)

    # ══════════════════════════════════════════════════════════════════════════
    # Use case 14 — Evaluate a result against ground truth
    # ══════════════════════════════════════════════════════════════════════════

    def evaluate_result(
        self,
        anomaly_result: AnomalyResult,
        ground_truth: List[int],
        n_total: int,
        rules: Optional[List[Rule]] = None,
    ) -> EvalMetrics:
        """
        Compute precision / recall / F1 for an existing ``AnomalyResult``.

        Useful when ground truth is obtained after detection, e.g. from an
        expert review or a labelled reference dataset.

        Parameters
        ----------
        anomaly_result : AnomalyResult
            Previously computed solver output to evaluate.
        ground_truth : list[int]
            True anomaly measurement indices.
        n_total : int
            Total measurements in the original (pre-solver) dataset.
        rules : list[Rule], optional
            If provided, feasibility of the clean dataset is also checked.

        Returns
        -------
        EvalMetrics
            Computed evaluation metrics.
        """
        feasible: bool = (
            self._engine.is_feasible(rules, anomaly_result.clean_dataset)
            if rules
            else True
        )
        return compute_metrics(
            anomalies_detected=anomaly_result.anomalies,
            ground_truth=ground_truth,
            n_total=n_total,
            elapsed_seconds=anomaly_result.elapsed_seconds,
            iterations=anomaly_result.iterations,
            feasible=feasible,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Additional public utilities
    # ══════════════════════════════════════════════════════════════════════════

    def list_solver_options(self) -> Dict[str, Any]:
        """
        Return the solver section of the active configuration.

        Useful for GUIs that need to present the available solver types
        and their tunable parameters to the user.

        Returns
        -------
        dict
            Deep copy of ``config["solver"]``; empty dict if absent.
        """
        return deepcopy(self._config.get("solver", {}))

    def list_sa_benchmark_configs(self) -> Dict[str, Dict[str, Any]]:
        """
        Return the named SA configurations used by the benchmark runner.

        Useful for GUIs that allow the user to select or customise solver
        configurations before running a benchmark.

        Returns
        -------
        dict
            Mapping of ``{config_name: parameter_dict}`` (deep copy).
        """
        return deepcopy(SA_CONFIGS)

    def get_benchmark_summary(self, bench_result: BenchmarkResult) -> str:
        """
        Format a ``BenchmarkResult`` summary as a human-readable string.

        Parameters
        ----------
        bench_result : BenchmarkResult
            Output of ``run_benchmark()``.

        Returns
        -------
        str
            Tabular summary suitable for logging or terminal display.
        """
        if bench_result.summary.empty:
            return "No benchmark data available."
        return bench_result.summary.to_string(index=False)

    # ══════════════════════════════════════════════════════════════════════════
    # Private helpers
    # ══════════════════════════════════════════════════════════════════════════

    # ── Configuration ─────────────────────────────────────────────────────────

    def _load_config_from_disk(self) -> Dict[str, Any]:
        """
        Read and parse ``config.yaml``.

        Returns an empty dict (with a warning) when the file is absent,
        so the backend still works with sensible defaults.
        """
        if not self._config_path.exists():
            log.warning(
                "Config file '%s' not found — using defaults.",
                self._config_path,
            )
            return {}
        with self._config_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        log.debug("Config loaded from '%s'.", self._config_path)
        return cfg

    def _save_config_to_disk(self, config: Dict[str, Any]) -> None:
        """Write *config* to ``config.yaml``, preserving key insertion order."""
        with self._config_path.open("w", encoding="utf-8") as fh:
            yaml.dump(config, fh, default_flow_style=False, sort_keys=False)

    def _validate_config(self, config: Dict[str, Any]) -> None:
        """
        Perform lightweight structural validation on a candidate configuration.

        Raises
        ------
        ConfigurationError
            On any detected structural problem.
        """
        valid_solvers = {"sa", "csp", "hybrid"}
        solver_default = config.get("solver", {}).get("default", "sa")
        if solver_default not in valid_solvers:
            raise ConfigurationError(
                f"solver.default '{solver_default}' is invalid.  "
                f"Valid options: {valid_solvers}"
            )

        if "llm" in config:
            valid_providers = {"ollama", "anthropic", "openai"}
            provider = config["llm"].get("provider", "").lower()
            if provider not in valid_providers:
                raise ConfigurationError(
                    f"llm.provider '{provider}' is invalid.  "
                    f"Valid options: {valid_providers}"
                )

    # ── Experiment examples ────────────────────────────────────────────────────

    def _load_examples(self) -> List[ExperimentTemplate]:
        """
        Parse ``experiment_examples.json`` into ``ExperimentTemplate`` objects.

        Raises
        ------
        FileNotFoundError
            If the examples file does not exist.
        """
        if not _EXAMPLES_PATH.exists():
            raise FileNotFoundError(
                f"Experiment examples file not found: {_EXAMPLES_PATH}"
            )
        with _EXAMPLES_PATH.open(encoding="utf-8") as fh:
            raw: Dict[str, Any] = json.load(fh)

        return [
            ExperimentTemplate(
                experiment_type=entry["type"],
                description=entry["description"],
                natural_language_rules=entry.get("natural_language_rules", []),
                context=entry["context_response"],
                rules=entry["rules_response"],
            )
            for entry in raw.get("experiments", [])
        ]

    def _load_rules_per_type(self) -> Dict[str, List[Dict[str, Any]]]:
        """Map each experiment type to its list of rule dicts from the examples file."""
        return {t.experiment_type: t.rules for t in self._load_examples()}

    # ── ExperimentSpec construction ───────────────────────────────────────────

    def _build_spec_from_template(
        self,
        template: ExperimentTemplate,
        measurements: List[Measurement],
    ) -> ExperimentSpec:
        """
        Assemble an ``ExperimentSpec`` from a built-in ``ExperimentTemplate``.

        The template's ``context_response`` and ``rules_response`` (already
        parsed from JSON) are used directly, bypassing the LLM entirely.
        """
        ctx = template.context
        schema_raw = ctx.get("schema", {})
        schema = ExperimentSchema(
            fields=schema_raw.get("fields", {}),
            key_field=schema_raw.get("key_field"),
            group_field=schema_raw.get("group_field"),
            ordered_by=schema_raw.get("ordered_by"),
        )
        rules = load_rules(template.rules)
        return ExperimentSpec(
            name=ctx.get("name", template.experiment_type),
            description=ctx.get("description", template.description),
            technique=ctx.get("technique", template.experiment_type),
            schema=schema,
            measurements=measurements,
            rules=rules,
            raw_input=template.description,
        )

    def _context_to_schema(self, context: Dict[str, Any]) -> ExperimentSchema:
        """Convert an LLM context response dict into an ``ExperimentSchema``."""
        raw = context.get("schema", {})
        return ExperimentSchema(
            fields=raw.get("fields", {}),
            key_field=raw.get("key_field"),
            group_field=raw.get("group_field"),
            ordered_by=raw.get("ordered_by"),
        )

    # ── Solver selection ──────────────────────────────────────────────────────

    def _resolve_solver(self, solver_name: Optional[str]) -> AnomalySolver:
        """
        Return a solver by name, or the lazily-initialised default.

        When *solver_name* is ``None`` the default configured solver is used.
        When *solver_name* is provided a fresh instance is created (allowing
        the same backend to run multiple solver types in one session).
        """
        if solver_name is not None:
            log.debug("Creating on-demand '%s' solver.", solver_name)
            return get_solver(name=solver_name, config_path=self._config_path)
        return self.solver  # uses cached default

    # ── Metrics helpers ───────────────────────────────────────────────────────

    def _compute_optional_metrics(
        self,
        result: AnomalyResult,
        ground_truth: Optional[List[int]],
        n_total: int,
        rules: Optional[List[Rule]] = None,
    ) -> Optional[EvalMetrics]:
        """
        Compute evaluation metrics only when ground truth is available.

        Returns ``None`` when *ground_truth* is ``None`` (e.g., real user data
        with no labelled anomalies).
        """
        if ground_truth is None:
            return None

        feasible: bool = (
            self._engine.is_feasible(rules, result.clean_dataset)
            if rules
            else True
        )
        return compute_metrics(
            anomalies_detected=result.anomalies,
            ground_truth=ground_truth,
            n_total=n_total,
            elapsed_seconds=result.elapsed_seconds,
            iterations=result.iterations,
            feasible=feasible,
        )

    # ── Data / schema helpers ─────────────────────────────────────────────────

    @staticmethod
    def _infer_schema_fields(
        measurements: List[Measurement],
    ) -> Dict[str, str]:
        """
        Derive field type strings from the first measurement's values.

        Maps Python types to the schema string labels used by the LLM pipeline:
        ``float``, ``int``, ``string``, ``list_float``, ``list_string``.
        """
        if not measurements:
            return {}
        result: Dict[str, str] = {}
        for name, value in measurements[0].fields.items():
            if isinstance(value, float):
                result[name] = "float"
            elif isinstance(value, int):
                result[name] = "int"
            elif isinstance(value, str):
                result[name] = "string"
            elif isinstance(value, list) and value:
                inner = "float" if isinstance(value[0], (int, float)) else "string"
                result[name] = f"list_{inner}"
            else:
                result[name] = type(value).__name__
        return result

    # ── Guards ────────────────────────────────────────────────────────────────

    def _require_llm(self) -> None:
        """Raise ``LLMUnavailableError`` if the LLM integration is missing."""
        if not _LLM_AVAILABLE:
            raise LLMUnavailableError(
                "LLM modules are not installed.  "
                "Install the required provider package "
                "(anthropic, openai, or the ollama client)."
            )


# ═════════════════════════════════════════════════════════════════════════════
# Convenience factory
# ═════════════════════════════════════════════════════════════════════════════


def create_backend(
    config_path: Union[str, Path] = _DEFAULT_CONFIG_PATH,
) -> AnomalyDetectionBackend:
    """
    Create and return a configured ``AnomalyDetectionBackend``.

    Intended as a single-call entry point for ``cli.py``, Jupyter notebooks,
    and GUI frontends::

        from main import create_backend
        backend = create_backend()

    Parameters
    ----------
    config_path : str or Path, optional
        Path to ``config.yaml``; defaults to ``<project_root>/config.yaml``.

    Returns
    -------
    AnomalyDetectionBackend
    """
    return AnomalyDetectionBackend(config_path=config_path)


# ═════════════════════════════════════════════════════════════════════════════
# Quick smoke test — executed only when running main.py directly
# ═════════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    import sys

    SEP = "─" * 62

    print(SEP)
    print("  Anomaly Detection System — backend self-test")
    print(SEP)

    backend = create_backend()

    # ── 1. List available experiments ──────────────────────────────────────────
    available = backend.get_available_experiments()
    print(f"\n[1]  Available experiments : {available}")

    # ── 2. Fetch a template ────────────────────────────────────────────────────
    tmpl = backend.get_experiment_template("ms1")
    print(
        f"[2]  MS1 template          : '{tmpl.context['name']}'"
        f"  ({len(tmpl.rules)} rules)"
    )

    # ── 3. Generate synthetic data ─────────────────────────────────────────────
    meas, gt = backend.generate_experiment_data("ms1", n=120, anomaly_rate=0.10)
    print(
        f"[3]  Generated data        : {len(meas)} measurements,"
        f" {len(gt)} ground-truth anomalies"
    )

    # ── 4. Run detection without LLM ───────────────────────────────────────────
    pipeline_result = backend.run_basic_experiment(
        "ms1", measurements=meas, ground_truth=gt
    )
    ar = pipeline_result.anomaly_result
    m = pipeline_result.eval_metrics
    metric_str = (
        f"P={m.precision:.3f}  R={m.recall:.3f}  F1={m.f1:.3f}"
        if m else "no metrics (no ground truth)"
    )
    print(
        f"[4]  Detection (no LLM)    : {len(ar.anomalies)} anomalies detected"
        f"  in {ar.elapsed_seconds:.2f}s  |  {metric_str}"
    )

    # ── 5. Inspect violations ──────────────────────────────────────────────────
    viol = backend.get_violations_summary(pipeline_result.experiment_spec)
    total_viols = sum(len(v) for v in viol.values())
    print(f"[5]  Violations (clean)    : {total_viols} remaining across {len(viol)} rules")

    # ── 6. Demonstrate config update ──────────────────────────────────────────
    original_default = backend.config.get("solver", {}).get("default", "sa")
    backend.update_config({"solver": {"default": "sa"}}, save_to_disk=False)
    print(f"[6]  Config update (no I/O): solver.default = 'sa'  (was '{original_default}')")

    # ── 7. Save results ────────────────────────────────────────────────────────
    out_path = backend.save_results(pipeline_result)
    print(f"[7]  Results saved         : {out_path}")

    # ── 8. Available solver options ────────────────────────────────────────────
    sa_configs = backend.list_sa_benchmark_configs()
    print(f"[8]  SA benchmark configs  : {list(sa_configs)}")

    print(f"\n{SEP}")
    print("  ✓  Self-test completed successfully.")
    print(SEP)

    sys.exit(0)
