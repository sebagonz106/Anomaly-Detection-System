"""
Visualisation functions for benchmark results.

Generates the four required plots:
    1. Convergence curves for SA variants on a specific instance.
    2. Heatmap of F1 score across solvers and anomaly rates.
    3. Boxplot of execution time per solver.
    4. Summary table (mean metrics per solver and experiment type).

All plots are saved to the `results/` directory (created automatically).
"""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def ensure_results_dir() -> None:
    """Create the `results/` directory if it does not exist."""
    Path("results").mkdir(exist_ok=True)


def plot_convergence(
    cost_histories: Dict[str, List[float]],
    title: str = "",
    save_path: str = "results/convergence.png",
) -> None:
    """
    Plot convergence curves of SA variants (cost vs. checkpoint).

    Parameters
    ----------
    cost_histories : dict[str, list[float]]
        Mapping from solver configuration name to a list of cost values
        recorded at regular intervals (e.g., every 500 iterations).
    title : str, optional
        Additional title text (e.g., experiment type and anomaly rate).
    save_path : str, default="results/convergence.png"
        Path where the figure will be saved.
    """
    ensure_results_dir()
    fig, ax = plt.subplots(figsize=(10, 5))
    for cfg, history in cost_histories.items():
        ax.plot(history, label=cfg, linewidth=2)

    ax.set_xlabel("Checkpoint (every 5*N iterations)", fontsize=12)
    ax.set_ylabel("Energy (E)", fontsize=12)
    ax.set_title(f"SA Convergence — {title}" if title else "SA Convergence")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_f1_heatmap(
    df: pd.DataFrame,
    save_path: str = "results/heatmap_f1.png",
) -> None:
    """
    Create a heatmap showing mean F1 score per (solver, anomaly_rate).

    Parameters
    ----------
    df : pd.DataFrame
        Benchmark DataFrame (output of run_benchmark). Must contain columns
        "solver", "anomaly_rate", and "f1".
    save_path : str, default="results/heatmap_f1.png"
        Output path for the heatmap.
    """
    ensure_results_dir()
    pivot = df.pivot_table(
        values="f1", index="solver", columns="anomaly_rate", aggfunc="mean"
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        ax=ax,
        vmin=0,
        vmax=1,
        cbar_kws={"label": "F1 Score"},
    )
    ax.set_title("F1 Score: Solver × Anomaly Rate")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_time_boxplot(
    df: pd.DataFrame,
    save_path: str = "results/time_boxplot.png",
) -> None:
    """
    Draw a boxplot comparing execution times across solvers.

    Parameters
    ----------
    df : pd.DataFrame
        Benchmark DataFrame with columns "solver" and "elapsed_seconds".
    save_path : str, default="results/time_boxplot.png"
        Output path.
    """
    ensure_results_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    df.boxplot(column="elapsed_seconds", by="solver", ax=ax)
    ax.set_title("Execution Time per Solver")
    ax.set_xlabel("Solver")
    ax.set_ylabel("Time (seconds)")
    ax.set_yscale("log")  # time often spans orders of magnitude
    plt.suptitle("")  # remove automatic 'boxplot grouped by solver'
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate benchmark results per (solver, exp_type).

    Returns a DataFrame with mean F1, precision, recall, time, and feasibility.

    Parameters
    ----------
    df : pd.DataFrame
        Benchmark output.

    Returns
    -------
    pd.DataFrame
        Aggregated summary.
    """
    return (
        df.groupby(["solver", "exp_type"])
        .agg(
            {
                "f1": "mean",
                "precision": "mean",
                "recall": "mean",
                "elapsed_seconds": "mean",
                "feasible": "mean",
            }
        )
        .round(4)
        .reset_index()
    )


def plot_all(df: pd.DataFrame, cost_histories_per_instance: Dict[str, Dict[str, List[float]]]) -> None:
    """
    Convenience function to generate all four plots from a benchmark DataFrame
    and a dictionary of cost histories.

    Parameters
    ----------
    df : pd.DataFrame
        Output of run_benchmark.
    cost_histories_per_instance : dict
        Nested dictionary: instance_name -> {config_name: history_list}.
        This is needed because the benchmark runner currently does not store
        cost histories (they are not returned by run_benchmark). You may need
        to extend run_benchmark to collect them, or generate convergence plots
        separately using the `SimulatedAnnealingSolver` directly.
    """
    plot_f1_heatmap(df)
    plot_time_boxplot(df)
    print("Summary table:\n", summary_table(df))
    # Convergence plots require custom data collection (not part of run_benchmark by default).
    for inst_name, histories in cost_histories_per_instance.items():
        plot_convergence(
            histories,
            title=inst_name,
            save_path=f"results/convergence_{inst_name.replace(' ', '_')}.png",
        )