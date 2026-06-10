#!/usr/bin/env python3
"""
cli.py — Unified command-line interface for the Anomaly Detection System.

Provides subcommand-based access to every major backend capability defined
in ``src/main.py``.  Each subcommand maps directly to one or more
``AnomalyDetectionBackend`` methods so the full public API is reachable.

Commands
--------
    detect      Detect anomalies (basic built-in rules or full LLM pipeline).
    generate    Generate and save annotated synthetic datasets.
    benchmark   Evaluate solvers across experiment types and anomaly rates.
    template    List and inspect built-in experiment templates.
    config      View, update, or reload the system configuration.
    inspect     Report per-rule violations on a dataset without solving.
    evaluate    Compute precision / recall / F1 for a saved result file.

Quick Examples
--------------
    # Basic detection on a synthetically generated MS1 dataset
    python cli.py detect --type ms1 --n 150 --rate 0.10 --solver hybrid

    # Detection on a real CSV file
    python cli.py detect --type dda --input data.csv

    # Full LLM pipeline with a user CSV
    python cli.py detect --pipeline \\
        --input data.csv --desc desc.txt --rules rules.txt

    # Generate a cross-product benchmark batch
    python cli.py generate --batch --types ms1 dda --rates 0.05 0.10

    # Run the benchmark and produce plots
    python cli.py benchmark --types ms1 --rates 0.10 0.20

    # List all built-in templates
    python cli.py template list

    # Show the DDA template with formal rule definitions
    python cli.py template show dda --rules

    # Update the default solver in-memory (no disk write)
    python cli.py config update solver.default=hybrid --no-save

    # Inspect violations on a CSV without running the solver
    python cli.py inspect --type ms1 --input data.csv

    # Evaluate a saved result against its embedded ground truth
    python cli.py evaluate --result results/result_20240101_120000.json

Run ``python cli.py <command> --help`` for per-command documentation.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Path bootstrap
# Supports two layouts:
#   Layout A — cli.py lives inside src/  (canonical project layout)
#   Layout B — cli.py lives at project root  (convenience invocation)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
if (_HERE / "main.py").exists():
    # Layout A: cli.py is already inside src/
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
else:
    # Layout B: cli.py is at project root, add src/ explicitly
    _SRC = _HERE / "src"
    if _SRC.exists() and str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))

from main import (  # noqa: E402  (import after path manipulation)
    AnomalyDetectionBackend,
    BackendError,
    BenchmarkResult,
    ConfigurationError,
    DataLoadError,
    ExperimentNotFoundError,
    LLMUnavailableError,
    PipelineResult,
    create_backend,
    _DEFAULT_CONFIG_PATH,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Visual / formatting constants
# ---------------------------------------------------------------------------
_WIDE  = "─" * 68
_THIN  = "·" * 68
_TICK  = "✓"
_CROSS = "✗"


# ═══════════════════════════════════════════════════════════════════════════════
# Output helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _banner(title: str, subtitle: str = "") -> None:
    """Print a prominent section header."""
    print(f"\n{_WIDE}")
    print(f"  {title}")
    if subtitle:
        print(f"  {subtitle}")
    print(_WIDE)


def _section(label: str) -> None:
    """Print a minor section divider."""
    pad = max(0, 52 - len(label))
    print(f"\n  ── {label} {'─' * pad}")


def _kv(key: str, value: Any, width: int = 24, indent: int = 4) -> None:
    """Print a left-aligned key: value line."""
    prefix = " " * indent
    key_col = f"{key}:".ljust(width)
    print(f"{prefix}{key_col}{value}")


def _ok(message: str) -> None:
    """Print a success confirmation line."""
    print(f"  {_TICK}  {message}")


def _err(message: str) -> None:
    """Print an error line to stderr and return; callers decide on exit."""
    print(f"[ERROR] {message}", file=sys.stderr)


def _print_metrics(metrics) -> None:
    """Pretty-print an EvalMetrics dataclass."""
    if metrics is None:
        print("    (ground truth unavailable - metrics not computed)")
        return
    _kv("Precision",      f"{metrics.precision:.4f}")
    _kv("Recall",         f"{metrics.recall:.4f}")
    _kv("F1 Score",       f"{metrics.f1:.4f}")
    _kv("Removed (%)",    f"{metrics.min_removal_pct:.2f} %")
    _kv("Feasible",       _TICK if metrics.feasible else _CROSS)
    _kv("Elapsed (s)",    f"{metrics.elapsed_seconds:.4f}")
    _kv("Iterations",     f"{metrics.iterations:,}")


def _print_anomaly_result(result, max_explanations: int = 5) -> None:
    """Print a structured summary of an AnomalyResult."""
    _kv("Solver",          result.solver_used)
    _kv("Anomalies found", len(result.anomalies))
    _kv("Elapsed (s)",     f"{result.elapsed_seconds:.4f}")
    _kv("Iterations",      f"{result.iterations:,}")

    if result.anomalies:
        preview = result.anomalies[:10]
        suffix  = f"  … (+{len(result.anomalies) - 10} more)" if len(result.anomalies) > 10 else ""
        _kv("Indices", str(preview) + suffix)

    if result.violations_per_rule:
        _section("Violations per rule")
        for rule_id, indices in sorted(result.violations_per_rule.items()):
            if indices:
                tail = f"  — first 5: {indices[:5]}" if len(indices) > 5 else f"  — {indices}"
                print(f"    {rule_id:<26s}{len(indices):>4d} violation(s){tail}")

    if result.explanations:
        shown = list(result.explanations.items())[:max_explanations]
        _section("Anomaly explanations (first few)")
        for idx, text in shown:
            wrapped = textwrap.fill(
                text, width=72,
                initial_indent="      ",
                subsequent_indent="      ",
            )
            print(f"\n    [Measurement {idx}]")
            print(wrapped)
        remaining = len(result.explanations) - max_explanations
        if remaining > 0:
            print(f"\n    … {remaining} additional explanation(s) stored in the output JSON.")


def _print_benchmark_summary(bench: BenchmarkResult) -> None:
    """Print a formatted summary table from a BenchmarkResult."""
    if bench.df.empty:
        print("  (no benchmark data produced)")
        return

    df = bench.summary
    if df.empty:
        return

    col = {"solver": 14, "exp_type": 14, "f1": 8, "precision": 10,
           "recall": 8, "elapsed_seconds": 12, "feasible": 9}
    header = (
        f"  {'Solver':<{col['solver']}}"
        f"{'Type':<{col['exp_type']}}"
        f"{'F1':>{col['f1']}}"
        f"{'Precision':>{col['precision']}}"
        f"{'Recall':>{col['recall']}}"
        f"{'Time (s)':>{col['elapsed_seconds']}}"
        f"{'Feasible':>{col['feasible']}}"
    )
    divider = "  " + "─" * sum(col.values())
    print(header)
    print(divider)
    for _, row in df.iterrows():
        print(
            f"  {str(row['solver']):<{col['solver']}}"
            f"{str(row['exp_type']):<{col['exp_type']}}"
            f"{row['f1']:>{col['f1']}.4f}"
            f"{row['precision']:>{col['precision']}.4f}"
            f"{row['recall']:>{col['recall']}.4f}"
            f"{row['elapsed_seconds']:>{col['elapsed_seconds']}.3f}"
            f"{'✓' if row['feasible'] > 0.5 else '✗':>{col['feasible']}}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Shared argument-group factories (added to multiple subparsers)
# ═══════════════════════════════════════════════════════════════════════════════

def _add_config_arg(p: argparse.ArgumentParser) -> None:
    """Attach the ``--config`` argument to a subparser."""
    p.add_argument(
        "--config",
        metavar="FILE",
        default=str(_DEFAULT_CONFIG_PATH),
        help="Path to config.yaml  (default: project-root config.yaml).",
    )


def _add_solver_arg(p: argparse.ArgumentParser) -> None:
    """Attach the ``--solver`` argument to a subparser."""
    p.add_argument(
        "--solver",
        choices=["sa", "csp", "hybrid"],
        default=None,
        metavar="{sa,csp,hybrid}",
        help="Solver to use  (default: value from config.yaml).",
    )


def _add_generation_args(p: argparse.ArgumentParser) -> None:
    """Attach dataset-generation arguments shared by detect and generate."""
    p.add_argument(
        "--n", type=int, default=None, metavar="INT",
        help="Dataset size.  Type-specific default when omitted.",
    )
    p.add_argument(
        "--rate", type=float, default=0.10, metavar="FLOAT",
        help="Per-measurement anomaly injection rate  (default: 0.10).",
    )
    p.add_argument(
        "--seed", type=int, default=None, metavar="INT",
        help="Random seed for reproducibility.",
    )
    p.add_argument(
        "--global-anomalies", action="store_true",
        help="Also inject global / group-scope anomalies.",
    )
    p.add_argument(
        "--global-rate", type=float, default=None, metavar="FLOAT",
        help="Injection rate for global anomalies  (default: same as --rate).",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Command handlers
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_detect(args: argparse.Namespace, backend: AnomalyDetectionBackend) -> int:
    """
    Detect anomalies in a dataset.

    Operates in two modes selected by the ``--pipeline`` flag:

    Basic mode (default)
        Uses the pre-defined rules from the built-in experiment template for
        ``--type``.  No LLM call is required.  Data can be provided via
        ``--input`` (CSV) or auto-generated with ``--n`` / ``--rate``.

    Pipeline mode (``--pipeline``)
        Invokes the full three-step LLM pipeline:
          A) Experiment context and schema extraction from ``--desc``.
          B) Rule formalisation from ``--rules``.
          C) Solver execution and (optionally) anomaly explanation.
        ``--desc`` and ``--rules`` are required in this mode.
    """
    pipeline_mode = args.pipeline
    exp_type      = getattr(args, "type", None)

    # ── Validate required arguments by mode ──────────────────────────────────
    if not pipeline_mode and not exp_type:
        _err("--type is required for basic detection mode (or use --pipeline).")
        return 1
    if pipeline_mode and not args.desc:
        _err("--desc (experiment description file) is required for --pipeline mode.")
        return 1
    if pipeline_mode and not args.rules:
        _err("--rules (natural-language rules file) is required for --pipeline mode.")
        return 1

    # ── Resolve optional input data ───────────────────────────────────────────
    measurements = None
    ground_truth = None

    if getattr(args, "input", None):
        inp = Path(args.input)
        if not inp.exists():
            _err(f"Input CSV file not found: {inp}")
            return 1
        print(f"  Loading data from '{inp}' …")
        try:
            measurements = backend.load_user_data(inp, delimiter=args.delimiter)
        except DataLoadError as exc:
            _err(str(exc))
            return 1
        print(f"  Loaded {len(measurements)} measurements.")

    if getattr(args, "ground_truth", None):
        gt_path = Path(args.ground_truth)
        if not gt_path.exists():
            _err(f"Ground truth file not found: {gt_path}")
            return 1
        try:
            with gt_path.open() as fh:
                ground_truth = json.load(fh)
            if not isinstance(ground_truth, list):
                raise ValueError("Expected a JSON array of integer indices.")
        except Exception as exc:
            _err(f"Cannot read ground truth: {exc}")
            return 1

    # ── Dispatch ──────────────────────────────────────────────────────────────
    if pipeline_mode:
        _banner(
            "Anomaly Detection  —  Full LLM Pipeline",
            "Steps: A) context  B) rules  C) solve + explain",
        )
        _kv("Mode",         "LLM pipeline")
        _kv("Solver",       args.solver or "default (config)")
        _kv("Explain",      "yes" if not args.no_explain else "no")

        desc_path  = Path(args.desc)
        rules_path = Path(args.rules)
        for label, p in [("Description", desc_path), ("Rules", rules_path)]:
            if not p.exists():
                _err(f"{label} file not found: {p}")
                return 1
            _kv(label + " file", str(p))

        description = desc_path.read_text(encoding="utf-8").strip()
        rules_text  = rules_path.read_text(encoding="utf-8").strip()
        print()

        try:
            result: PipelineResult = backend.run_full_pipeline(
                description       = description,
                rules_text        = rules_text,
                measurements      = measurements,
                solver_name       = args.solver,
                experiment_type   = exp_type,
                ground_truth      = ground_truth,
                n                 = args.n,
                anomaly_rate      = args.rate,
                seed              = args.seed,
                inject_global     = args.global_anomalies,
                explain           = not args.no_explain,
            )
        except LLMUnavailableError as exc:
            _err(f"LLM unavailable: {exc}")
            return 1
        except Exception as exc:
            _err(f"Pipeline failed: {exc}")
            log.debug("Pipeline exception", exc_info=True)
            return 1

    else:
        # Basic mode: built-in template rules, no LLM required
        _banner(
            f"Anomaly Detection  —  Basic Mode  [{exp_type.upper() if exp_type else "???"}]",
            "Using built-in template rules — no LLM required.",
        )
        _kv("Experiment type", exp_type)
        _kv("Solver",          args.solver or "default (config)")
        if measurements:
            _kv("Data",        f"{len(measurements)} measurements from '{args.input}'")
        else:
            _kv("Data",        f"synthetic  n={args.n or 'default'}  rate={args.rate:.0%}")
        _kv("Explain (LLM)",   "yes" if args.explain else "no")
        print()

        try:
            result = backend.run_basic_experiment(
                experiment_type = exp_type,
                measurements    = measurements,
                solver_name     = args.solver,
                ground_truth    = ground_truth,
                n               = args.n,
                anomaly_rate    = args.rate,
                seed            = args.seed,
                inject_global   = args.global_anomalies,
                explain         = args.explain,
            )
        except ExperimentNotFoundError as exc:
            _err(str(exc))
            return 1
        except LLMUnavailableError as exc:
            _err(f"LLM unavailable (required for --explain): {exc}")
            return 1
        except Exception as exc:
            _err(f"Detection failed: {exc}")
            log.debug("Detection exception", exc_info=True)
            return 1

    # ── Print results ─────────────────────────────────────────────────────────
    _section("Detection Result")
    _print_anomaly_result(result.anomaly_result)

    if result.eval_metrics is not None:
        _section("Evaluation Metrics")
        _print_metrics(result.eval_metrics)
        if result.ground_truth is not None:
            _kv("Ground-truth size", len(result.ground_truth))

    if result.ground_truth is None and not getattr(args, "ground_truth", None):
        print("\n  (Tip: provide --ground-truth <file> to compute precision / recall / F1.)")

    # ── Persist output ────────────────────────────────────────────────────────
    if not args.no_save:
        out = backend.save_results(result, output_path=getattr(args, "output", None))
        _section("Output")
        _ok(f"Result saved ->{out}")

    print()
    return 0


def cmd_generate(args: argparse.Namespace, backend: AnomalyDetectionBackend) -> int:
    """
    Generate synthetic annotated benchmark datasets and write them as JSON files.

    In **batch mode** (``--batch``), a full cross-product of ``--types`` ×
    ``--rates`` is produced.  In **single mode** (default), one file is
    written per entry in ``--types``, using the ``--rate`` value.
    """
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.batch:
        types = args.types or None   # None ->generator defaults to all four
        rates = args.rates or None   # None ->generator defaults to [0.05, 0.10, 0.20, 0.30]
        _banner("Synthetic Data Generator  —  Batch Mode")
        _kv("Types",            ", ".join(types) if types else "ms1 · dda · proteomics · isotope")
        _kv("Rates",            str(rates) if rates else "0.05 · 0.10 · 0.20 · 0.30")
        _kv("Global anomalies", "yes" if args.global_anomalies else "no")
        _kv("Seed",             args.seed or "backend default")
        _kv("Output dir",       out_dir)
        print()

        try:
            instances = backend.generate_batch(
                experiment_types = types,
                anomaly_rates    = rates,
                inject_global    = args.global_anomalies,
                seed             = args.seed,
            )
        except Exception as exc:
            _err(f"Batch generation failed: {exc}")
            return 1

        paths = backend._simulator.save_instances(instances, path=str(out_dir))
        print(f"  Generated {len(paths)} instance(s) ->{out_dir}\n")
        for inst, path in zip(instances, paths):
            info = backend._simulator.describe_instance(inst)
            print(
                f"    [{info['experiment_type']:>12s}]"
                f"  rate={info['anomaly_rate']:.0%}"
                f"  n={info['n_total']:>4d}"
                f"  anomalies={info['n_anomalies']:>3d}"
                f"  ->{Path(path).name}"
            )

    else:
        # Single / multi-type mode
        types = args.types or ["ms1"]
        _banner("Synthetic Data Generator  —  Single Mode")
        _kv("Types",            ", ".join(types))
        _kv("Anomaly rate",     f"{args.rate:.0%}")
        _kv("Dataset size",     args.n or "type-specific default")
        _kv("Global anomalies", "yes" if args.global_anomalies else "no")
        _kv("Seed",             args.seed or "backend default")
        _kv("Output dir",       out_dir)
        print()

        for exp_type in types:
            try:
                meas, gt = backend.generate_experiment_data(
                    experiment_type    = exp_type,
                    n                  = args.n,
                    anomaly_rate       = args.rate,
                    seed               = args.seed,
                    inject_global      = args.global_anomalies,
                    global_anomaly_rate= args.global_rate,
                )
            except ExperimentNotFoundError as exc:
                _err(str(exc))
                return 1

            rate_pct  = int(round(args.rate * 100))
            out_file  = out_dir / f"{exp_type}_ar{rate_pct:02d}.json"
            payload   = {
                "experiment_type": exp_type,
                "anomaly_rate":    args.rate,
                "ground_truth":    gt,
                "measurements": [
                    {"index": m.index, "fields": m.fields, "raw_row": m.raw_row}
                    for m in meas
                ],
            }
            with out_file.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)

            _ok(
                f"[{exp_type:>12s}]"
                f"  {len(meas):>4d} measurements"
                f"  {len(gt):>3d} anomalies"
                f"  ->{out_file.name}"
            )

    print()
    return 0


def cmd_benchmark(args: argparse.Namespace, backend: AnomalyDetectionBackend) -> int:
    """
    Evaluate all solver configurations across experiment types and anomaly rates.

    By default runs SA-base, SA-strict, SA-soft, and (for small datasets) CSP,
    across a cross-product of four experiment types × four anomaly rates.
    Results are written to a CSV file and visualisation plots are produced.
    """
    types   = args.types or None
    rates   = args.rates or None
    out_dir = Path(args.output) if args.output else None

    _banner("Solver Benchmark")
    _kv("Types",            ", ".join(types) if types else "ms1 · dda · proteomics · isotope")
    _kv("Rates",            str(rates) if rates else "0.05 · 0.10 · 0.20 · 0.30")
    _kv("Global anomalies", "yes" if args.global_anomalies else "no")
    _kv("CSP solver",       "disabled" if args.no_csp else f"enabled  (n ≤ {args.threshold})")
    _kv("Max CSP removals", args.max_csp)
    _kv("Generate plots",   "no" if args.no_plots else "yes")
    _kv("Save CSV",         "no" if args.no_csv   else "yes")
    _kv("Output dir",       out_dir or "results/")
    print()

    try:
        bench: BenchmarkResult = backend.run_benchmark(
            experiment_types  = types,
            anomaly_rates     = rates,
            inject_global     = args.global_anomalies,
            include_csp       = not args.no_csp,
            small_threshold   = args.threshold,
            max_csp_removals  = args.max_csp,
            save_csv          = not args.no_csv,
            generate_plots    = not args.no_plots,
            output_dir        = out_dir,
        )
    except Exception as exc:
        _err(f"Benchmark failed: {exc}")
        log.debug("Benchmark exception", exc_info=True)
        return 1

    _section("Performance Summary (mean per solver × type)")
    _print_benchmark_summary(bench)

    _section("Statistics")
    _kv("Total records",    len(bench.df))
    _kv("Solvers compared", bench.df["solver"].nunique() if not bench.df.empty else 0)
    _kv("Cost histories",   len(bench.cost_histories))

    if not bench.df.empty:
        best_row = bench.df.loc[bench.df["f1"].idxmax()]
        _section("Best single result")
        _kv("Solver",        best_row["solver"])
        _kv("Type",          best_row["exp_type"])
        _kv("Anomaly rate",  f"{best_row['anomaly_rate']:.0%}")
        _kv("F1",            f"{best_row['f1']:.4f}")

    print()
    return 0


def cmd_template(args: argparse.Namespace, backend: AnomalyDetectionBackend) -> int:
    """
    Browse built-in experiment templates.

    Sub-actions
    -----------
    list  — print all available type identifiers.
    show  — print full details for one template type.
    """
    action = args.template_action

    if action == "list":
        _banner("Built-in Experiment Templates")
        names = backend.get_available_experiments()
        for name in names:
            tmpl = backend.get_experiment_template(name)
            technique = tmpl.context.get("technique", "?")
            n_rules   = len(tmpl.rules)
            n_nl      = len(tmpl.natural_language_rules)
            _kv(name, f"technique={technique:<18s}  {n_rules} formal rules  {n_nl} NL rules")
        print(f"\n  Total: {len(names)} templates available.\n")
        return 0

    if action == "show":
        exp_type = args.exp_type
        try:
            tmpl = backend.get_experiment_template(exp_type)
        except ExperimentNotFoundError as exc:
            _err(str(exc))
            return 1

        _banner(
            f"Template: {exp_type}",
            tmpl.context.get("name", exp_type),
        )
        _kv("Technique",   tmpl.context.get("technique", "—"))
        _kv("Rules",       f"{len(tmpl.rules)} formal  /  {len(tmpl.natural_language_rules)} natural-language")

        _section("Description")
        print(textwrap.fill(
            tmpl.description, width=72,
            initial_indent="    ",
            subsequent_indent="    ",
        ))

        _section("Natural-Language Rules")
        for i, rule_text in enumerate(tmpl.natural_language_rules, 1):
            print(f"    {i:>2}.  {rule_text}")

        if args.schema:
            _section("Inferred Schema")
            schema_raw = tmpl.context.get("schema", {})
            fields = schema_raw.get("fields", {})
            for field_name, field_type in fields.items():
                _kv(field_name, field_type)
            for meta_key in ("key_field", "group_field", "ordered_by"):
                val = schema_raw.get(meta_key)
                if val is not None:
                    _kv(meta_key, val)

        if args.rules:
            _section("Formal Rule Definitions")
            for rule in tmpl.rules:
                print(json.dumps(rule, indent=4))
                print()

        if args.full:
            _section("Full Context JSON")
            print(json.dumps(tmpl.context, indent=2))

        print()
        return 0

    _err(f"Unknown template action: '{action}'")
    return 1


def cmd_config(args: argparse.Namespace, backend: AnomalyDetectionBackend) -> int:
    """
    View, update, or reload the system configuration.

    Sub-actions
    -----------
    view    — print the active configuration as YAML.
    update  — deep-merge one or more KEY=VALUE pairs (dotted keys supported).
    reload  — discard in-memory changes and reload config.yaml from disk.
    """
    import yaml  # local import; always available (PyYAML is in requirements)

    action = args.config_action

    if action == "view":
        _banner("Active Configuration")
        print(yaml.dump(backend.config, default_flow_style=False, sort_keys=False))
        return 0

    if action == "update":
        if not args.assignments:
            _err("Provide at least one KEY=VALUE assignment.")
            return 1

        updates: Dict[str, Any] = {}
        for assignment in args.assignments:
            if "=" not in assignment:
                _err(f"Invalid format (expected KEY=VALUE): '{assignment}'")
                return 1
            key, _, raw_val = assignment.partition("=")

            # Try to interpret the value as JSON (number / bool / null / array)
            try:
                val: Any = json.loads(raw_val)
            except json.JSONDecodeError:
                val = raw_val  # treat as plain string

            # Support dotted keys:  "solver.default=hybrid"
            parts = key.strip().split(".")
            node: Dict[str, Any] = updates
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = val

        save = not getattr(args, "no_save", False)
        _banner("Configuration Update")
        print(f"  Assignments : {args.assignments}")
        print(f"  Write disk  : {'yes' if save else 'no (--no-save)'}")
        print()

        try:
            new_cfg = backend.update_config(updates, save_to_disk=save)
        except ConfigurationError as exc:
            _err(str(exc))
            return 1

        # Show only the top-level keys that were changed
        _section("Updated sections")
        for top_key in updates:
            if top_key in new_cfg:
                snippet = yaml.dump({top_key: new_cfg[top_key]}, default_flow_style=False)
                print(textwrap.indent(snippet, "    "))
        _ok("Configuration updated.")
        print()
        return 0

    if action == "reload":
        _banner("Configuration Reload")
        cfg = backend.reload_config()
        _kv("Reloaded from",  str(backend._config_path))
        _kv("solver.default", cfg.get("solver", {}).get("default", "—"))
        _kv("llm.provider",   cfg.get("llm", {}).get("provider", "—"))
        _ok("Configuration reloaded from disk.")
        print()
        return 0

    _err(f"Unknown config action: '{action}'")
    return 1


def cmd_inspect(args: argparse.Namespace, backend: AnomalyDetectionBackend) -> int:
    """
    Report per-rule violations on a dataset without running the solver.

    Useful for quick data-quality checks or rule-tuning before committing
    to a full detection run.  The dataset can be loaded from a CSV file or
    generated synthetically if ``--input`` is omitted.
    """
    exp_type = getattr(args, "type")
    _banner(f"Rule Violation Inspection  —  {exp_type.upper()}")

    # ── Resolve dataset ───────────────────────────────────────────────────────
    measurements = None
    ground_truth: List[int] = []

    if getattr(args, "input", None):
        inp = Path(args.input)
        if not inp.exists():
            _err(f"Input file not found: {inp}")
            return 1
        try:
            measurements = backend.load_user_data(inp, delimiter=args.delimiter)
            _kv("Data source", f"'{inp}'  ({len(measurements)} rows)")
        except DataLoadError as exc:
            _err(str(exc))
            return 1

    # ── Load template ─────────────────────────────────────────────────────────
    try:
        template = backend.get_experiment_template(exp_type)
    except ExperimentNotFoundError as exc:
        _err(str(exc))
        return 1

    if measurements is None:
        measurements, ground_truth = backend.generate_experiment_data(
            experiment_type = exp_type,
            n               = args.n,
            anomaly_rate    = args.rate,
            seed            = args.seed,
        )
        _kv("Data source", f"synthetic  n={len(measurements)}  rate={args.rate:.0%}")

    spec = backend._build_spec_from_template(template, measurements)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    violations = backend.get_violations_summary(spec)
    total_v    = sum(len(v) for v in violations.values())
    flagged    = {idx for v in violations.values() for idx in v}

    _section("Summary")
    _kv("Rules evaluated",        len(violations))
    _kv("Total violations",       total_v)
    _kv("Measurements flagged",   len(flagged))
    _kv("Dataset size",           len(measurements))
    if ground_truth:
        _kv("Ground-truth anomalies", len(ground_truth))
        tp = len(flagged & set(ground_truth))
        _kv("True positives (rules)",  tp)
        _kv("False negatives",         len(set(ground_truth) - flagged))

    if not args.summary:
        _section("Per-rule breakdown")
        for rule in spec.rules:
            indices = violations.get(rule.id, [])
            status  = _TICK if not indices else f"{_CROSS}  {len(indices):>3d} violation(s)"
            sev     = f"[{rule.severity.value}]"
            print(f"    {sev:<8s} {rule.id:<26s}{status}")
            if indices:
                preview = indices[:8]
                suffix  = " …" if len(indices) > 8 else ""
                print(f"             Indices: {preview}{suffix}")

    print()
    return 0


def cmd_evaluate(args: argparse.Namespace, backend: AnomalyDetectionBackend) -> int:
    """
    Compute detection metrics for a previously saved result JSON.

    Loads the detected anomaly indices from ``--result`` and compares them
    against a known ground truth (from ``--truth``, ``--truth-list``, or
    embedded in the result file itself) to produce precision, recall, F1,
    and removal percentage.
    """
    from domain.models import AnomalyResult  # local import after path fix

    _banner("Result Evaluation")

    # ── Load saved result ─────────────────────────────────────────────────────
    result_path = Path(args.result)
    if not result_path.exists():
        _err(f"Result file not found: {result_path}")
        return 1

    with result_path.open(encoding="utf-8") as fh:
        saved = json.load(fh)

    detected: List[int]  = saved.get("anomalies", [])
    n_total: int         = saved.get("experiment", {}).get("n_measurements", 0)
    solver_label: str    = saved.get("solver", "unknown")

    _kv("Result file",       result_path)
    _kv("Solver recorded",   solver_label)
    _kv("Dataset size",      n_total)
    _kv("Detected anomalies", len(detected))

    # ── Resolve ground truth ──────────────────────────────────────────────────
    ground_truth: Optional[List[int]] = None

    if args.truth:
        tp = Path(args.truth)
        if not tp.exists():
            _err(f"Ground truth file not found: {tp}")
            return 1
        with tp.open() as fh:
            ground_truth = json.load(fh)
        _kv("Ground truth source", str(tp))
    elif args.truth_list:
        ground_truth = args.truth_list
        _kv("Ground truth source", "inline (--truth-list)")
    elif saved.get("ground_truth") is not None:
        ground_truth = saved["ground_truth"]
        _kv("Ground truth source", "embedded in result file")

    if ground_truth is None:
        _err("No ground truth found.  Use --truth <file>, --truth-list <int...>, "
             "or ensure the result file contains 'ground_truth'.")
        return 1

    _kv("Ground truth size", len(ground_truth))
    print()

    # ── Compute metrics via backend ───────────────────────────────────────────
    dummy = AnomalyResult(
        anomalies          = detected,
        clean_dataset      = [],
        violations_per_rule= {},
        explanations       = {},
        solver_used        = solver_label,
        iterations         = saved.get("iterations", 0),
        elapsed_seconds    = saved.get("elapsed_seconds", 0.0),
    )

    metrics = backend.evaluate_result(
        anomaly_result = dummy,
        ground_truth   = ground_truth,
        n_total        = n_total,
    )

    _section("Metrics")
    _print_metrics(metrics)
    print()
    return 0


# ═══════════════════════════════════════════════════════════════════════════════
# Parser construction
# ═══════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    """
    Construct and return the root argument parser with all subcommands.

    Returns
    -------
    argparse.ArgumentParser
        Fully configured parser; call ``.parse_args()`` to consume argv.
    """
    root = argparse.ArgumentParser(
        prog="cli.py",
        description=textwrap.dedent("""\
            ┌─────────────────────────────────────────────────────────────┐
            │   Anomaly Detection System — Command-Line Interface         │
            │   Analytical Chemistry · MS1 · DDA · Proteomics · Isotope  │
            └─────────────────────────────────────────────────────────────┘

            Detect anomalies in mass-spectrometry and proteomics data using
            CSP, Simulated Annealing, or a Hybrid solver, with optional LLM
            context extraction, rule formalisation, and explanation.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run  python cli.py <command> --help  for per-command details.",
    )
    root.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG-level logging.",
    )
    _add_config_arg(root)

    sub = root.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    # ── detect ────────────────────────────────────────────────────────────────
    detect_p = sub.add_parser(
        "detect",
        help="Detect anomalies in a dataset.",
        description=textwrap.dedent("""\
            Run anomaly detection in basic mode (built-in template rules, no LLM)
            or full LLM pipeline mode (--pipeline).

            Basic mode:   python cli.py detect --type ms1 [--input data.csv]
            LLM pipeline: python cli.py detect --pipeline \\
                              --input data.csv --desc desc.txt --rules rules.txt
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    detect_p.add_argument(
        "--type", "-t",
        choices=["ms1", "dda", "proteomics", "isotope"],
        default=None,
        help="Experiment type (required for basic mode).",
    )
    detect_p.add_argument("--input", "-i",   metavar="FILE",
        help="CSV data file.  Synthetic data is generated when omitted.")
    detect_p.add_argument("--delimiter",      default=",", metavar="CHAR",
        help="CSV column separator  (default: ',').")
    detect_p.add_argument("--ground-truth",   metavar="FILE",
        help="JSON file with true anomaly indices for evaluation.")
    detect_p.add_argument("--pipeline",       action="store_true",
        help="Use the full LLM pipeline instead of built-in rules.")
    detect_p.add_argument("--desc",           metavar="FILE",
        help="[Pipeline] Experiment description text file.")
    detect_p.add_argument("--rules",          metavar="FILE",
        help="[Pipeline] Natural-language quality-rules text file.")
    detect_p.add_argument("--no-explain",     action="store_true",
        help="[Pipeline] Skip the LLM anomaly-explanation step.")
    detect_p.add_argument("--explain",        action="store_true",
        help="[Basic] Request LLM explanations for detected anomalies.")
    _add_solver_arg(detect_p)
    _add_generation_args(detect_p)
    detect_p.add_argument("--output", "-o",   metavar="FILE",
        help="Output JSON path  (auto-named when omitted).")
    detect_p.add_argument("--no-save",        action="store_true",
        help="Do not write a result JSON file.")
    _add_config_arg(detect_p)

    # ── generate ──────────────────────────────────────────────────────────────
    gen_p = sub.add_parser(
        "generate",
        help="Generate and save synthetic benchmark datasets.",
        description=textwrap.dedent("""\
            Create annotated synthetic datasets with injected anomalies and
            write them to JSON files.

            Single:  python cli.py generate --types ms1 dda --rate 0.10
            Batch:   python cli.py generate --batch --types ms1 --rates 0.05 0.20
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    gen_p.add_argument(
        "--types", nargs="+",
        choices=["ms1", "dda", "proteomics", "isotope"],
        metavar="TYPE",
        help="Experiment type(s)  (default: ms1 for single mode).",
    )
    gen_p.add_argument(
        "--rates", nargs="+", type=float, metavar="FLOAT",
        help="Anomaly rates for batch mode  (default: 0.05 0.10 0.20 0.30).",
    )
    gen_p.add_argument(
        "--batch", action="store_true",
        help="Generate a full types × rates cross-product.",
    )
    _add_generation_args(gen_p)
    gen_p.add_argument(
        "--output", "-o", metavar="DIR", default="results/instances/",
        help="Output directory  (default: results/instances/).",
    )
    _add_config_arg(gen_p)

    # ── benchmark ─────────────────────────────────────────────────────────────
    bench_p = sub.add_parser(
        "benchmark",
        help="Run the full solver benchmark across experiment types and rates.",
        description=textwrap.dedent("""\
            Evaluate SA-base, SA-strict, SA-soft (and optionally CSP) across a
            cross-product of experiment types and anomaly rates.  Produces a
            CSV file and visualisation plots.

            python cli.py benchmark
            python cli.py benchmark --types ms1 dda --rates 0.10 0.20 --no-csp
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    bench_p.add_argument("--types", nargs="+",
        choices=["ms1", "dda", "proteomics", "isotope"], metavar="TYPE",
        help="Experiment types to benchmark  (default: all four).")
    bench_p.add_argument("--rates", nargs="+", type=float, metavar="FLOAT",
        help="Anomaly rates to sweep  (default: 0.05 0.10 0.20 0.30).")
    bench_p.add_argument("--global-anomalies", action="store_true",
        help="Inject global / group anomalies during generation.")
    bench_p.add_argument("--no-csp", action="store_true",
        help="Skip the exact CSP solver.")
    bench_p.add_argument("--threshold", type=int, default=150, metavar="INT",
        help="Max dataset size eligible for CSP  (default: 150).")
    bench_p.add_argument("--max-csp", type=int, default=50, metavar="INT",
        help="Max removals searched by CSP  (default: 50).")
    bench_p.add_argument("--output", "-o", metavar="DIR",
        help="Output directory  (default: results/).")
    bench_p.add_argument("--no-plots", action="store_true",
        help="Skip visualisation plot generation.")
    bench_p.add_argument("--no-csv", action="store_true",
        help="Skip writing benchmark_results.csv.")
    _add_config_arg(bench_p)

    # ── template ──────────────────────────────────────────────────────────────
    tmpl_p = sub.add_parser(
        "template",
        help="List or inspect built-in experiment templates.",
        description="Browse the pre-defined templates used by basic detection mode.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    tmpl_sub = tmpl_p.add_subparsers(dest="template_action", metavar="<action>")
    tmpl_sub.required = True

    tmpl_list = tmpl_sub.add_parser("list", help="List all available template identifiers.")
    _add_config_arg(tmpl_list)

    tmpl_show = tmpl_sub.add_parser("show", help="Print details for a specific template.")
    tmpl_show.add_argument("exp_type", metavar="TYPE",
        help="Experiment type identifier  (e.g. ms1, dda, proteomics, isotope).")
    tmpl_show.add_argument("--rules",  action="store_true",
        help="Include formal rule definitions (JSON).")
    tmpl_show.add_argument("--schema", action="store_true",
        help="Include the inferred dataset schema.")
    tmpl_show.add_argument("--full",   action="store_true",
        help="Print the complete context JSON.")
    _add_config_arg(tmpl_show)

    # ── config ────────────────────────────────────────────────────────────────
    cfg_p = sub.add_parser(
        "config",
        help="View, update, or reload the system configuration.",
        description=textwrap.dedent("""\
            Manage config.yaml at runtime.

            view    — print the active configuration as YAML.
            update  — deep-merge KEY=VALUE assignments (dotted-key notation).
            reload  — discard in-memory state and reload config.yaml from disk.

            Examples:
              python cli.py config view
              python cli.py config update solver.default=hybrid llm.provider=anthropic
              python cli.py config update benchmark.n_instances=20 --no-save
              python cli.py config reload
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cfg_sub = cfg_p.add_subparsers(dest="config_action", metavar="<action>")
    cfg_sub.required = True

    cfg_view = cfg_sub.add_parser("view", help="Print active configuration.")
    _add_config_arg(cfg_view)

    cfg_upd = cfg_sub.add_parser("update", help="Update configuration values.")
    cfg_upd.add_argument("assignments", nargs="+", metavar="KEY=VALUE",
        help="Dotted key=value pairs  (e.g. solver.default=hybrid).")
    cfg_upd.add_argument("--no-save", action="store_true",
        help="Do not write changes back to config.yaml.")
    _add_config_arg(cfg_upd)

    cfg_rel = cfg_sub.add_parser("reload", help="Reload config.yaml from disk.")
    _add_config_arg(cfg_rel)

    # ── inspect ───────────────────────────────────────────────────────────────
    insp_p = sub.add_parser(
        "inspect",
        help="Report rule violations on a dataset without solving.",
        description=textwrap.dedent("""\
            Evaluate the built-in rules for a given experiment type and report
            per-rule violation counts without running any solver.

            python cli.py inspect --type dda --input data.csv
            python cli.py inspect --type ms1 --n 200 --rate 0.15 --summary
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    insp_p.add_argument("--type", "-t", required=True,
        choices=["ms1", "dda", "proteomics", "isotope"],
        help="Experiment type (selects the rule set to apply).")
    insp_p.add_argument("--input", "-i", metavar="FILE",
        help="CSV data file  (synthetic if omitted).")
    insp_p.add_argument("--delimiter", default=",", metavar="CHAR",
        help="CSV column separator  (default: ',').")
    insp_p.add_argument("--n",    type=int,   default=None, metavar="INT",
        help="Synthetic dataset size.")
    insp_p.add_argument("--rate", type=float, default=0.10, metavar="FLOAT",
        help="Anomaly rate for synthetic generation  (default: 0.10).")
    insp_p.add_argument("--seed", type=int,   default=None, metavar="INT",
        help="Random seed.")
    insp_p.add_argument("--summary", action="store_true",
        help="Show violation counts only (no individual indices).")
    _add_config_arg(insp_p)

    # ── evaluate ──────────────────────────────────────────────────────────────
    eval_p = sub.add_parser(
        "evaluate",
        help="Compute detection metrics for a saved result JSON.",
        description=textwrap.dedent("""\
            Load a saved result JSON and compare its detected anomalies against
            a known ground truth to compute precision, recall, F1, and removal %.

            python cli.py evaluate --result results/result_*.json
            python cli.py evaluate --result result.json --truth truth.json
            python cli.py evaluate --result result.json --truth-list 3 17 42
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    eval_p.add_argument("--result", "-r", required=True, metavar="FILE",
        help="Path to a saved result JSON file.")
    eval_p.add_argument("--truth",  metavar="FILE",
        help="JSON file containing ground-truth anomaly indices.")
    eval_p.add_argument("--truth-list", nargs="+", type=int, metavar="INT",
        help="Ground-truth indices provided inline (space-separated).")
    _add_config_arg(eval_p)

    return root


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    """
    Parse command-line arguments, initialise the backend, and dispatch.

    Returns
    -------
    int
        Exit code: 0 on success, non-zero on error or user interrupt.
    """
    parser = build_parser()
    args   = parser.parse_args()

    # ── Logging setup ─────────────────────────────────────────────────────────
    level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level  = level,
        format = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt= "%H:%M:%S",
    )

    # ── Backend initialisation ────────────────────────────────────────────────
    config_path = getattr(args, "config", str(_DEFAULT_CONFIG_PATH))
    try:
        backend = create_backend(config_path=config_path)
    except Exception as exc:
        _err(f"Failed to initialise backend: {exc}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    # ── Command dispatch ──────────────────────────────────────────────────────
    _dispatch = {
        "detect":    cmd_detect,
        "generate":  cmd_generate,
        "benchmark": cmd_benchmark,
        "template":  cmd_template,
        "config":    cmd_config,
        "inspect":   cmd_inspect,
        "evaluate":  cmd_evaluate,
    }

    handler = _dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        return 1

    try:
        return handler(args, backend)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.", file=sys.stderr)
        return 130
    except BackendError as exc:
        _err(str(exc))
        return 1
    except Exception as exc:
        _err(f"Unexpected error: {exc}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
