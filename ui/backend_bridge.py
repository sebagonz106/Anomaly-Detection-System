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

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── Backend import ───────────────────────────────────────
from src.main import ( # Possible import error
    AnomalyDetectionBackend,
    create_backend,
    PipelineResult,
    BenchmarkResult,
    ExperimentTemplate,
    LLMUnavailableError,
    BackendError,
    ExperimentNotFoundError,
    DataLoadError,
)
from src.domain.models import Measurement, Rule, ExperimentSpec, AnomalyResult
from src.evaluation.metrics import EvalMetrics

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
    

def safe_generate_experiment_data(
    experiment_type: str,
    n: Optional[int] = None,
    anomaly_rate: Optional[float] = None,
    seed: Optional[int] = None,
    inject_global: bool = False,
    global_anomaly_rate: Optional[float] = None,
) -> Tuple[Optional[Tuple[List[Measurement], List[int]]], str]:
    """
    Wrapper for backend.generate_experiment_data().

    Returns ((measurements, ground_truth), "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().generate_experiment_data(
            experiment_type=experiment_type,
            n=n,
            anomaly_rate=anomaly_rate,
            seed=seed,
            inject_global=inject_global,
            global_anomaly_rate=global_anomaly_rate,
        )
        return result, ""
    except ExperimentNotFoundError as e:
        return None, f"Experiment type not found: {e}"
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_load_user_data(
    csv_path: str,
    delimiter: str = ",",
) -> Tuple[Optional[List[Measurement]], str]:
    """
    Wrapper for backend.load_user_data().

    Returns (measurements, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().load_user_data(csv_path, delimiter=delimiter)
        return result, ""
    except FileNotFoundError as e:
        return None, f"File not found: {e}"
    except DataLoadError as e:
        return None, f"Data load error: {e}"
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_get_available_experiments() -> Tuple[Optional[List[str]], str]:
    """
    Wrapper for backend.get_available_experiments().

    Returns (experiment_types, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().get_available_experiments()
        return result, ""
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_get_experiment_template(
    experiment_type: str,
) -> Tuple[Optional[ExperimentTemplate], str]:
    """
    Wrapper for backend.get_experiment_template().

    Returns (template, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().get_experiment_template(experiment_type)
        return result, ""
    except ExperimentNotFoundError as e:
        return None, f"Experiment type not found: {e}"
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_list_solver_options() -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Wrapper for backend.list_solver_options().

    Returns (solver_options_dict, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().list_solver_options()
        return result, ""
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_list_sa_benchmark_configs() -> Tuple[Optional[Dict[str, Dict[str, Any]]], str]:
    """
    Wrapper for backend.list_sa_benchmark_configs().

    Returns (configs_dict, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().list_sa_benchmark_configs()
        return result, ""
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_get_violations_summary(
    spec: ExperimentSpec,
    measurements: Optional[List[Measurement]] = None,
) -> Tuple[Optional[Dict[str, List[int]]], str]:
    """
    Wrapper for backend.get_violations_summary().

    Returns (violations_dict, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().get_violations_summary(spec, measurements=measurements)
        return result, ""
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def safe_evaluate_result(
    anomaly_result: AnomalyResult,
    ground_truth: List[int],
    n_total: int,
    rules: Optional[List[Rule]] = None,
) -> Tuple[Optional[EvalMetrics], str]:
    """
    Wrapper for backend.evaluate_result().

    Returns (eval_metrics, "") on success,
            (None, error_message) on failure.
    """
    try:
        result = get_backend().evaluate_result(
            anomaly_result=anomaly_result,
            ground_truth=ground_truth,
            n_total=n_total,
            rules=rules,
        )
        return result, ""
    except BackendError as e:
        return None, f"Backend error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"