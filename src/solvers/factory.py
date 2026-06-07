"""
Factory for creating anomaly detection solvers from configuration.

This module centralises solver selection and configuration loading,
following the same pattern as the LLM factory.

The configuration file (config.yaml) must contain a 'solver' section:

    solver:
      default: hybrid          # or 'sa', 'csp'
      csp:
        max_removals: 50
      sa:
        T_initial: 1.0
        T_final: 0.001
        cooling: 0.995
        max_iter: 15000
        alpha: 100.0
        beta: 10.0
        gamma: 1.0
        swap_prob: 0.2
        seed: 42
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
"""

from pathlib import Path
from typing import Any

import yaml

from solvers.base_solver import AnomalySolver
from solvers.csp_solver import CSPSolver
from solvers.sa_solver import SimulatedAnnealingSolver
from solvers.hybrid_solver import HybridSolver


def load_solver_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """
    Load the solver section from a YAML configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to the configuration file.

    Returns
    -------
    dict[str, Any]
        The 'solver' section of the configuration.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    KeyError
        If the 'solver' section is missing.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if "solver" not in config:
        raise KeyError("Missing 'solver' section in configuration.")

    return config["solver"]


def get_solver(
    name: str | None = None,
    config_path: str | Path = "config.yaml",
    **overrides,
) -> AnomalySolver:
    """
    Create a solver instance based on configuration and optional overrides.

    Parameters
    ----------
    name : str, optional
        Solver name: 'csp' or 'sa'. If not provided, reads from config['solver']['active'].
    config_path : str or Path
        Path to the configuration file.
    **overrides
        Additional keyword arguments that override the configuration parameters.

    Returns
    -------
    AnomalySolver
        Configured solver instance.

    Raises
    ------
    ValueError
        If the solver name is unknown.
    """
    solver_config = load_solver_config(config_path)

    if name is None:
        name = solver_config.get("active")
        if name is None:
            raise ValueError(
                "No solver name provided and no 'active' solver defined in config."
            )

    name = name.lower()
    params = solver_config.get(name, {})

    # Apply overrides
    params.update(overrides)

    if name == "csp":
        return CSPSolver(**params)
    elif name == "sa":
        return SimulatedAnnealingSolver(**params)
    elif name == "hybrid":
        return HybridSolver(**params)
    else:
        raise ValueError(f"Unknown solver name: {name}. Choose 'csp' or 'sa'.")