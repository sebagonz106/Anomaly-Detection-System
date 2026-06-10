#!/usr/bin/env python3
"""
Integration test for the evaluation module.

This script tests:
- metrics.compute_metrics
- benchmark.run_benchmark (with real CSP and SA solvers)
- plots generation (saves to ./test_evaluation_results/ directory)

It uses actual synthetic data from MassSpecSimulator and real rule
evaluation. No mocks - everything runs with default parameters.

The test is both a verification (assertions on metrics) and a
functionality demonstration (prints progress and generates plots).

Run with:
    pytest test_evaluation.py -v
or as a standalone script:
    python test_evaluation.py

All plots are saved to ./test_results/ for manual inspection.
"""

import shutil
import pandas as pd
import pytest

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

# Local imports
from domain.generator import MassSpecSimulator
from evaluation.metrics import compute_metrics, EvalMetrics
from evaluation.benchmark import run_benchmark, SA_CONFIGS
from evaluation.plots import (
    plot_f1_heatmap,
    plot_time_boxplot,
    summary_table,
    plot_convergence,
)

# ----------------------------------------------------------------------
# Fixtures (only used when running via pytest)
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def test_output_dir() -> Path:
    """Create a clean test output directory."""
    path = Path("tests", "test_evaluation_results")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="module")
def small_instances():
    """Generate a small batch of synthetic instances (one exp type, two rates)."""
    sim = MassSpecSimulator(seed=42)
    # Use only ms1 with two anomaly rates to keep runtime short
    instances = sim.generate_batch(
        experiment_types=["ms1"],
        anomaly_rates=[0.05, 0.10]
    )
    return instances


@pytest.fixture(scope="module")
def rules_per_type():
    """Define one simple HARD rule for ms1."""
    return {
        "ms1": [
            {
                "id": "R_mz_range",
                "rule_type": "range",
                "fields": ["mz"],
                "params": {"min": 100.0, "max": 1000.0},
                "description": "m/z must be between 100 and 1000 Da",
                "severity": "hard",
                "scope": "individual",
            }
        ]
    }


# ----------------------------------------------------------------------
# Unit tests for metrics.py
# ----------------------------------------------------------------------

def test_compute_metrics_perfect():
    """Perfect detection: all ground truth found, no false positives."""
    anomalies_detected = [1, 2, 5]
    ground_truth = [1, 2, 5]
    metrics = compute_metrics(
        anomalies_detected=anomalies_detected,
        ground_truth=ground_truth,
        n_total=10,
        elapsed_seconds=0.123,
        iterations=100,
        feasible=True,
    )
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.min_removal_pct == 30.0  # 3/10
    assert metrics.elapsed_seconds == 0.123
    assert metrics.iterations == 100
    assert metrics.feasible is True


def test_compute_metrics_partial():
    """Partial detection: some found, some missed, some false positives."""
    anomalies_detected = [1, 3, 4]   # 4 is FP
    ground_truth = [1, 2, 3]         # 2 is FN
    metrics = compute_metrics(
        anomalies_detected=anomalies_detected,
        ground_truth=ground_truth,
        n_total=10,
        elapsed_seconds=0.456,
        iterations=50,
        feasible=False,
    )
    # TP = {1,3} -> 2; FP = {4} -> 1; FN = {2} -> 1
    assert abs(metrics.precision - 2 / 3) < 1e-3        # 0.6667
    assert abs(metrics.recall - 2 / 3) < 1e-3           # 0.6667
    assert abs(metrics.f1 - 2 / 3) < 1e-3               # 0.6667
    assert abs(metrics.min_removal_pct - 30.0) < 1e-3
    assert metrics.feasible is False


# ----------------------------------------------------------------------
# Integration tests for benchmark.py and plots.py
# ----------------------------------------------------------------------

class TestEvaluationIntegration:
    """Run real benchmark on small instances and generate plots."""

    @pytest.mark.usefixtures("test_output_dir")
    def test_benchmark_runs_and_returns_dataframe(
        self, small_instances, rules_per_type, test_output_dir
    ):
        """Run run_benchmark with CSP and SA, verify output structure."""
        df, cost_histories = run_benchmark(
            instances=small_instances,
            rules_per_type=rules_per_type,
            include_csp_for_small=True,
            small_threshold=200,   # ensure CSP runs (our instances are small)
        )

        # Check DataFrame content
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        required_cols = {"exp_type", "anomaly_rate", "solver", "f1", "elapsed_seconds", "feasible"}
        assert required_cols.issubset(df.columns)

        # SA should always produce a feasible solution (may be false if rules impossible)
        # For our simple range rule, SA should find a solution.
        sa_rows = df[df["solver"].str.startswith("SA")]
        assert len(sa_rows) > 0
        # Check that cost histories were collected
        assert len(cost_histories) > 0
        for inst_key, solvers in cost_histories.items():
            for solver_name, history in solvers.items():
                assert isinstance(history, list)
                assert len(history) > 0
                # History should be non-increasing (roughly)
                assert history[0] >= history[-1]

        # CSP should have run (since small_threshold high)
        csp_rows = df[df["solver"] == "CSP"]
        assert len(csp_rows) > 0
        # All CSP rows should be feasible
        assert csp_rows["feasible"].all()

        # Save DataFrame for manual inspection
        df.to_csv(test_output_dir / "benchmark_results.csv", index=False)

        # Generate and save plots
        plot_f1_heatmap(df, save_path=str(test_output_dir / "heatmap_f1.png"))
        assert (test_output_dir / "heatmap_f1.png").exists()
        assert (test_output_dir / "heatmap_f1.png").stat().st_size > 0

        plot_time_boxplot(df, save_path=str(test_output_dir / "time_boxplot.png"))
        assert (test_output_dir / "time_boxplot.png").exists()
        assert (test_output_dir / "time_boxplot.png").stat().st_size > 0

        summary = summary_table(df)
        assert(summary is not None)
        assert(len(summary) > 0)
        print("\nSummary table:")
        print(summary)

        # Plot convergence for the first instance that has histories
        if cost_histories:
            first_instance = next(iter(cost_histories))
            plot_convergence(
                cost_histories[first_instance],
                title=first_instance,
                save_path=str(test_output_dir / f"convergence_{first_instance}.png")
            )
            assert (test_output_dir / f"convergence_{first_instance}.png").exists()
            assert (test_output_dir / f"convergence_{first_instance}.png").stat().st_size > 0

        # Additional sanity: F1 scores should be between 0 and 1
        assert df["f1"].between(0, 1).all()
        assert df["elapsed_seconds"].ge(0).all()

    def test_benchmark_handles_missing_rules(self, small_instances):
        """If no rules are defined for an experiment type, skip instance."""
        empty_rules = {}
        df, _ = run_benchmark(small_instances, empty_rules, include_csp_for_small=False)
        assert df.empty  # because we provided no rules

    def test_benchmark_without_csp(self, small_instances, rules_per_type):
        """Only SA solvers run when include_csp_for_small=False."""
        df, _ = run_benchmark(
            small_instances, rules_per_type,
            include_csp_for_small=False
        )
        assert "CSP" not in df["solver"].unique()
        assert any(s.startswith("SA") for s in df["solver"].unique())
    
    @pytest.mark.slow
    def test_high_complexity_sa_benchmark(self, test_output_dir):
        """
        Run benchmark on a larger dataset (500 rows) with multiple rules.
        Only SA solvers are used (CSP would be too slow).
        """
        import numpy as np

        # 1. Generate a large synthetic instance (MS1, 500 peaks, 10% anomalies)
        sim = MassSpecSimulator(seed=123)
        measurements, ground_truth = sim.generate_ms1(n=500, anomaly_rate=0.10)

        # 2. Define several rules (mix of HARD and SOFT)
        rules_list = [
            {
                "id": "R_mz_range",
                "rule_type": "range",
                "fields": ["mz"],
                "params": {"min": 100, "max": 1000},
                "description": "m/z must be in [100, 1000]",
                "severity": "hard",
                "scope": "individual",
            },
            {
                "id": "R_snr_threshold",
                "rule_type": "threshold",
                "fields": ["snr"],
                "params": {"operator": ">", "value": 3.0},
                "description": "SNR must be > 3",
                "severity": "hard",
                "scope": "individual",
            },
            {
                "id": "R_intensity_positive",
                "rule_type": "threshold",
                "fields": ["intensity"],
                "params": {"operator": ">", "value": 0.0},
                "description": "Intensity must be positive",
                "severity": "hard",
                "scope": "individual",
            },
            {
                "id": "R_rt_monotonic",
                "rule_type": "monotonic",
                "fields": ["rt"],
                "params": {"order": "increasing"},
                "description": "Retention time must increase",
                "severity": "soft",
                "scope": "global",
            },
        ]

        # 3. Wrap into a single-instance list
        instance = {
            "experiment_type": "ms1",
            "anomaly_rate": 0.10,
            "measurements": measurements,
            "ground_truth": ground_truth,
        }
        instances = [instance]
        rules_per_type = {"ms1": rules_list}

        # 4. Run benchmark (CSP disabled because n=500 > small_threshold)
        df, cost_histories = run_benchmark(
            instances=instances,
            rules_per_type=rules_per_type,
            include_csp_for_small=False,   # important: CSP would be too slow
            small_threshold=200,
        )

        # 5. Assertions
        assert len(df) == len(SA_CONFIGS)   # one row per SA variant
        assert df["feasible"].all()         # all solutions should satisfy HARD rules
        assert (df["f1"] > 0.5).all()       # reasonable detection performance

        # 6. Verify that cost histories are captured
        for cfg in SA_CONFIGS.keys():
            assert cfg in cost_histories["ms1_ar10"]

        # 7. (Optional) check execution time - SA should finish in < 30 seconds
        assert (df["elapsed_seconds"] < 30).all()

        # 8. Generate and save a convergence plot for the first SA config
        first_cfg = list(SA_CONFIGS.keys())[0]
        plot_convergence(
            {first_cfg: cost_histories["ms1_ar10"][first_cfg]},
            title="High complexity (500 rows)",
            save_path=str(test_output_dir / "convergence_high_complexity.png"),
        )
        assert (test_output_dir / "convergence_high_complexity.png").exists()

        print("\nHigh-complexity test passed. F1 scores:")
        print(df[["solver", "f1", "elapsed_seconds"]])

    @pytest.mark.very_slow
    def test_csp_vs_sa_comparison_via_benchmark(self, test_output_dir):
        """
        Compare CSP and SA on 120 rows, 5 rules, using run_benchmark.
        """
        # 1. Generate a single instance with 120 rows, 10% anomalies
        sim = MassSpecSimulator(seed=42)
        measurements, ground_truth = sim.generate_ms1(n=120, anomaly_rate=0.10)

        # 2. Define exactly 5 rules (mix of HARD and SOFT)
        rules_dict = [
            {
                "id": "R1_mz_range",
                "rule_type": "range",
                "fields": ["mz"],
                "params": {"min": 100, "max": 1000},
                "description": "m/z in [100,1000]",
                "severity": "hard",
                "scope": "individual",
            },
            {
                "id": "R2_snr_threshold",
                "rule_type": "threshold",
                "fields": ["snr"],
                "params": {"operator": ">", "value": 10.0},
                "description": "SNR > 10",
                "severity": "hard",
                "scope": "individual",
            },
            {
                "id": "R3_intensity_positive",
                "rule_type": "threshold",
                "fields": ["intensity"],
                "params": {"operator": ">", "value": 0.0},
                "description": "positive intensity",
                "severity": "hard",
                "scope": "individual",
            },
            {
                "id": "R4_uniqueness_mz",
                "rule_type": "uniqueness",
                "fields": ["mz"],
                "params": {},
                "description": "m/z should be unique",
                "severity": "soft",
                "scope": "global",
            },
            {
                "id": "R5_rt_monotonic",
                "rule_type": "monotonic",
                "fields": ["rt"],
                "params": {"order": "increasing"},
                "description": "retention time increasing",
                "severity": "soft",
                "scope": "global",
            },
        ]

        # 3. Wrap into a single-instance list
        instance = {
            "experiment_type": "ms1",
            "anomaly_rate": 0.10,
            "measurements": measurements,
            "ground_truth": ground_truth,
        }
        instances = [instance]
        rules_per_type = {"ms1": rules_dict}

        # 4. Run benchmark (CSP will run because small_threshold=200 > 120)
        df, cost_histories = run_benchmark(
            instances=instances,
            rules_per_type=rules_per_type,
            include_csp_for_small=True,
            small_threshold=200,   # ensures CSP runs for n=120
            max_csp_removals = 75
        )

        # 5. Extract results
        # SA results: we have three variants; pick the one with highest F1 for comparison
        sa_rows = df[df["solver"].str.startswith("SA")]
        best_sa = sa_rows.loc[sa_rows["f1"].idxmax()]

        # Handle CSP: if not present, run manually with higher max_removals
        csp_rows = df[df["solver"] == "CSP"]
        csp_row = csp_rows.iloc[0]

        if csp_row is not None and best_sa is not None:
            # 6. Print comparison
            print("\n" + "="*60)
            print("COMPARISON: CSP (exact) vs SA (heuristic, best variant)")
            print("="*60)
            print(f"CSP:")
            print(f"  F1 = {csp_row['f1']:.4f}")
            print(f"  Removals = {csp_row['min_removal_pct']:.2f}% of 120 rows")
            print(f"  Time = {csp_row['elapsed_seconds']:.5f}s")
            print(f"  Feasible = {csp_row['feasible']}")
            print(f"\nSA ({best_sa['solver']}):")
            print(f"  F1 = {best_sa['f1']:.4f}")
            print(f"  Removals = {best_sa['min_removal_pct']:.2f}% of 120 rows")
            print(f"  Time = {best_sa['elapsed_seconds']:.5f}s")
            print(f"  Feasible = {best_sa['feasible']}")

            # 7. Basic assertions
            assert csp_row["feasible"], "CSP solution should be feasible"
            assert best_sa["feasible"], "SA solution should be feasible"
            # Check metrics are in valid range.
            assert 0 <= float(csp_row["f1"]) <= 1
            assert 0 <= best_sa["f1"] <= 1
            # CSP should have equal or higher F1 than SA
            assert best_sa["f1"] <= float(csp_row["f1"])

            # 8. Save results
            comparison_df = pd.DataFrame({
                "solver": ["CSP", best_sa["solver"]],
                "f1": [csp_row["f1"], best_sa["f1"]],
                "removal_pct": [csp_row["min_removal_pct"], best_sa["min_removal_pct"]],
                "time_sec": [csp_row["elapsed_seconds"], best_sa["elapsed_seconds"]],
                "feasible": [csp_row["feasible"], best_sa["feasible"]],
            })
            comparison_df.to_csv(test_output_dir / "csp_sa_comparison.csv", index=False)
            print(f"\nComparison saved to {test_output_dir / 'csp_sa_comparison.csv'}")

            # 9. Generate comparison plots
            # Save F1 heatmap (though only one instance, still works)
            plot_f1_heatmap(df, save_path=str(test_output_dir / "comparison_heatmap.png"))
            assert (test_output_dir / "comparison_heatmap.png").exists()

            # Time boxplot
            plot_time_boxplot(df, save_path=str(test_output_dir / "comparison_time_boxplot.png"))
            assert (test_output_dir / "comparison_time_boxplot.png").exists()

            # For convergence, we need the cost history of the best SA solver
            if cost_histories:
                # cost_histories key format: f"{exp_type}_ar{int(anomaly_rate*100)}"
                instance_key = "ms1_ar10"
                if instance_key in cost_histories:
                    best_sa_name = best_sa["solver"]
                    if best_sa_name in cost_histories[instance_key]:
                        plot_convergence(
                            {best_sa_name: cost_histories[instance_key][best_sa_name]},
                            title=f"Convergence - {best_sa_name}",
                            save_path=str(test_output_dir / f"convergence_{best_sa_name}.png")
                        )
                        assert (test_output_dir / f"convergence_{best_sa_name}.png").exists()

            print(f"\nPlots saved to {test_output_dir}/")
        elif best_sa is not None:
            print(f"\nSA ({best_sa['solver']}):")
            print(f"  F1 = {best_sa['f1']:.4f}")
            print(f"  Removals = {best_sa['min_removal_pct']:.2f}% of 120 rows")
            print(f"  Time = {best_sa['elapsed_seconds']:.5f}s")
            print(f"  Feasible = {best_sa['feasible']}")

            assert best_sa["feasible"] is True, "SA solution should be feasible"
            assert 0 <= best_sa["f1"] <= 1
        elif csp_row is not None:
            print(f"CSP:")
            print(f"  F1 = {csp_row['f1']:.4f}")
            print(f"  Removals = {csp_row['min_removal_pct']:.2f}% of 120 rows")
            print(f"  Time = {csp_row['elapsed_seconds']:.5f}s")
            print(f"  Feasible = {csp_row['feasible']}")
            
            assert csp_row["feasible"], "CSP solution should be feasible"
            assert 0 <= float(csp_row["f1"]) <= 1

# ----------------------------------------------------------------------
# Standalone execution (if run as script)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Running evaluation integration test as script ===\n")
    # Generate instances
    sim = MassSpecSimulator(seed=42)
    instances = sim.generate_batch(experiment_types=["ms1"], anomaly_rates=[0.05, 0.10])
    rules = {
        "ms1": [
            {
                "id": "R_mz_range",
                "rule_type": "range",
                "fields": ["mz"],
                "params": {"min": 100, "max": 1000},
                "description": "m/z in [100,1000]",
                "severity": "hard",
            }
        ]
    }
    print("Running benchmark...")
    df, cost_hist = run_benchmark(instances, rules, include_csp_for_small=True, small_threshold=200)
    print(f"Benchmark completed. DataFrame shape: {df.shape}")
    print("F1 scores by solver:\n", df.groupby("solver")["f1"].describe())

    # Create output directory
    out_dir = Path("test_results_standalone")
    out_dir.mkdir(exist_ok=True)
    plot_f1_heatmap(df, save_path=str(out_dir / "heatmap.png"))
    plot_time_boxplot(df, save_path=str(out_dir / "time_boxplot.png"))
    if cost_hist:
        first = next(iter(cost_hist))
        plot_convergence(cost_hist[first], title=first, save_path=str(out_dir / "convergence.png"))
    print(f"\nPlots saved to {out_dir}/")
    print("\nSummary table:")
    print(summary_table(df))