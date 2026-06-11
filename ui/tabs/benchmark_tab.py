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

# ./ui/tabs/benchmark_tab.py -> ./results/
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

            with gr.Accordion("Advanced Options", open=False) as csp_options_group:
                with gr.Row():
                    small_threshold_num = gr.Number(
                        value=150, label="CSP Instance Size Limit", precision=0
                    )
                    max_csp_rem_num = gr.Number(
                        value=50, label="CSP Max Removals", precision=0
                    )
                    
            include_csp_chk.change(
                                fn=lambda x: gr.update(visible=x),
                                inputs=[include_csp_chk],
                                outputs=[csp_options_group],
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

        if err or result is None:
            err_html = f'<p class="status-err">✗ {err or "Unable to complete benchamrk evaluation"}</p>'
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
        
        
        # Status: summarizing
        yield (
            gr.update(value='<p class="status-info">⏳ Summarizing results…</p>'),
            gr.update(value='<p class="status-info">⏳ Summarizing…</p>'),
            gr.update(value='<p class="status-info">…</p>'),
            gr.update(value=None),   # heatmap
            gr.update(value=None),   # boxplot
            gr.update(value=None),   # gallery
            gr.update(value=None),   # raw_df
            None,                    # benchmark_state
        )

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

        # status: done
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