"""
Integration tests for the AnomalyDetectionBackend.

These tests verify end-to-end workflows:
- Data generation + rule enforcement (if implemented)
- Template loading
- Spec construction
- Basic detection (no LLM)
- Full pipeline
- Result persistence and reloading
- Violation inspection
- Metrics evaluation
- Benchmark (slow)

All components are real; no mocks are used except for the LLM (using MockLLMAgent,
which is a real implementation that returns predefined responses).
"""

import json
import pytest

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from main import create_backend, AnomalyDetectionBackend, LLMUnavailableError
from domain.models import Severity, ExperimentSpec

@pytest.fixture(scope="module")
def backend() -> AnomalyDetectionBackend:
    """Return a backend instance with default configuration."""
    return create_backend()


@pytest.fixture
def small_ms1_data(backend):
    """Generate a small MS1 dataset with 30 measurements, 10% anomalies."""
    meas, gt = backend.generate_experiment_data("ms1", n=30, anomaly_rate=0.10)
    return meas, gt


# ----------------------------------------------------------------------
# Tests for experiment templates
# ----------------------------------------------------------------------

def test_get_experiment_template(backend):
    tmpl = backend.get_experiment_template("ms1")
    assert tmpl.experiment_type == "ms1"
    assert tmpl.description
    assert len(tmpl.rules) > 0
    assert tmpl.context["technique"] == "MS1"


def test_available_experiments(backend):
    avail = backend.get_available_experiments()
    assert "ms1" in avail
    assert "dda" in avail
    assert "proteomics" in avail
    assert "isotope" in avail


# ----------------------------------------------------------------------
# Tests for data generation
# ----------------------------------------------------------------------

def test_generate_experiment_data(backend, small_ms1_data):
    meas, gt = small_ms1_data
    assert len(meas) == 30
    assert len(gt) > 0
    # Check that all measurements have the expected fields
    for m in meas:
        assert "mz" in m.fields
        assert "intensity" in m.fields


def test_generate_experiment_data_with_global_anomalies(backend):
    meas, gt = backend.generate_experiment_data(
        "ms1", n=30, anomaly_rate=0.10, inject_global=True
    )
    # Global anomalies should add more entries to ground_truth
    # At least some global anomalies should be present
    assert len(gt) > 0


# ----------------------------------------------------------------------
# Tests for spec building
# ----------------------------------------------------------------------

def test_build_spec_from_template(backend, small_ms1_data):
    meas, gt = small_ms1_data
    template = backend.get_experiment_template("ms1")
    spec = backend._build_spec_from_template(template, meas)
    assert isinstance(spec, ExperimentSpec)
    assert len(spec.rules) == len(template.rules)
    assert spec.measurements == meas


def test_build_experiment_spec_programmatic(backend):
    meas, _ = backend.generate_experiment_data("ms1", n=10)
    rules_dicts = [
        {
            "id": "R1",
            "rule_type": "range",
            "fields": ["mz"],
            "params": {"min": 100, "max": 1000},
            "description": "m/z range",
        }
    ]
    spec = backend.build_experiment_spec(
        name="test",
        description="test description",
        technique="MS1",
        measurements=meas,
        rules_dicts=rules_dicts,
    )
    assert spec.name == "test"
    assert len(spec.rules) == 1


# ----------------------------------------------------------------------
# Tests for basic detection (no LLM)
# ----------------------------------------------------------------------

def test_run_basic_experiment(backend, small_ms1_data):
    meas, gt = small_ms1_data
    result = backend.run_basic_experiment(
        "ms1", measurements=meas, ground_truth=gt
    )
    assert result.anomaly_result is not None
    assert result.anomaly_result.solver_used is not None
    # The solver should have removed at least some points
    assert len(result.anomaly_result.anomalies) > 0
    # Metrics should be computed because ground truth is provided
    assert result.eval_metrics is not None
    assert 0 <= result.eval_metrics.precision <= 1


def test_run_basic_experiment_without_ground_truth(backend):
    meas, _ = backend.generate_experiment_data("ms1", n=30, anomaly_rate=0.10)
    result = backend.run_basic_experiment("ms1", measurements=meas)
    assert result.anomaly_result is not None
    assert result.eval_metrics is None  # no ground truth
    assert result.ground_truth is None


# ----------------------------------------------------------------------
# Tests for full pipeline (with real LLM, slow)
# ----------------------------------------------------------------------

@pytest.mark.slow
def test_full_pipeline_with_real_llm(backend, small_ms1_data):
    """
    Test the full LLM pipeline using the real configured LLM agent (e.g., Ollama).
    This is slow and requires a running LLM service.
    """
    try:
        agent = backend.agent  # This initialises the agent (will raise if unavailable)
    except LLMUnavailableError as e:
        pytest.skip(f"LLM agent not available: {e}")

    meas, gt = small_ms1_data
    description = "LC-MS survey scan of m/z peaks"
    rules_text = "m/z must be between 100 and 1000. SNR should be > 10."

    result = backend.run_full_pipeline(
        description=description,
        rules_text=rules_text,
        measurements=meas,
        experiment_type="ms1",
        ground_truth=gt,
        explain=False,  # skip explanation to save time
    )
    assert result.anomaly_result is not None
    assert result.experiment_spec is not None
    assert result.experiment_spec.technique == "MS1"
    assert len(result.anomaly_result.anomalies) > 0

# ----------------------------------------------------------------------
# Tests for result persistence and loading
# ----------------------------------------------------------------------

def test_save_and_load_results(backend, small_ms1_data, tmp_path):
    meas, gt = small_ms1_data
    result = backend.run_basic_experiment("ms1", measurements=meas, ground_truth=gt)
    out_path = tmp_path / "result.json"
    saved_path = backend.save_results(result, output_path=out_path)
    assert saved_path.exists()
    # Load back manually
    data = json.loads(saved_path.read_text())
    assert "anomalies" in data
    assert "solver" in data
    assert "eval_metrics" in data
    # Check that the loaded anomalies match the original
    assert data["anomalies"] == result.anomaly_result.anomalies


def test_load_instance_from_json(backend, tmp_path):
    # Generate a batch instance and save it
    sim = backend._simulator
    instances = sim.generate_batch(experiment_types=["ms1"], anomaly_rates=[0.1])
    sim.save_instances(instances, path=str(tmp_path))
    json_file = tmp_path / "ms1_ar10_0.json"
    meas, gt = backend.load_instance_from_json(json_file)
    assert len(meas) > 0
    assert len(gt) > 0


# ----------------------------------------------------------------------
# Tests for violation inspection
# ----------------------------------------------------------------------

def test_get_violations_summary(backend, small_ms1_data):
    meas, gt = small_ms1_data
    template = backend.get_experiment_template("ms1")
    spec = backend._build_spec_from_template(template, meas)
    violations = backend.get_violations_summary(spec)
    assert isinstance(violations, dict)
    # At least some rules should have violations (due to generator vs rules)
    total_viols = sum(len(v) for v in violations.values())
    assert total_viols > 0


# ----------------------------------------------------------------------
# Tests for metrics evaluation
# ----------------------------------------------------------------------

def test_evaluate_result(backend, small_ms1_data):
    meas, gt = small_ms1_data
    result = backend.run_basic_experiment("ms1", measurements=meas, ground_truth=gt)
    # Now evaluate separately using the backend method
    metrics = backend.evaluate_result(
        anomaly_result=result.anomaly_result,
        ground_truth=gt,
        n_total=len(meas),
        rules=result.experiment_spec.rules,
    )
    assert metrics is not None
    assert 0 <= metrics.precision <= 1
    assert 0 <= metrics.recall <= 1


# ----------------------------------------------------------------------
# Tests for benchmark (slow)
# ----------------------------------------------------------------------

@pytest.mark.slow
def test_benchmark(backend):
    # Run a minimal benchmark (only ms1, one rate) without saving CSV or plots
    bench = backend.run_benchmark(
        experiment_types=["ms1"],
        anomaly_rates=[0.1],
        include_csp=False,   # CSP may be slow
        save_csv=False,
        generate_plots=False,
    )
    df = bench.df
    assert not df.empty
    # Check that all expected solver configs are present
    expected_solvers = {"SA-base", "SA-strict", "SA-soft"}
    actual_solvers = set(df["solver"].unique())
    # The benchmark might also include CSP if we enabled it; but we disabled.
    assert expected_solvers.issubset(actual_solvers)


# ----------------------------------------------------------------------
# Test configuration update (no disk write)
# ----------------------------------------------------------------------

def test_update_config(backend):
    original_solver = backend.config.get("solver", {}).get("default", "sa")
    backend.update_config({"solver": {"default": "csp"}}, save_to_disk=False)
    new_solver = backend.config.get("solver", {}).get("default")
    assert new_solver == "csp"
    # Reset to original to avoid side effects
    backend.update_config({"solver": {"default": original_solver}}, save_to_disk=False)


# ----------------------------------------------------------------------
# Run all tests if executed directly
# ----------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])