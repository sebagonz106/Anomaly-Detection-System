"""
detection_tab.py
----------------
Tab 1: Experiment Detection

Two modes selectable via a radio button:
    A. Built-in Experiment — uses pre‑defined templates, no LLM required.
       Calls: run_basic_experiment()
    B. Custom Data (LLM Pipeline) — user supplies CSV + description + rules.
       Calls: run_full_pipeline()

Both modes share the same results panel (right column).
The current PipelineResult is stored in a gr.State so the download
button can reference it without re‑running the experiment.
"""

import gradio as gr
import pandas as pd
from typing import Tuple, Any

from ui.backend_bridge import (
    get_backend,
    safe_run_basic_experiment,
    safe_run_full_pipeline,
    safe_save_results,
)
from ui.components.results_panel import build_results_panel
from ui.components.metrics_card import build_metrics_html, build_solver_info_html
from ui.components.violations_table import build_violations_df, build_anomaly_df
from ui.utils.formatters import (
    measurements_preview_dataframe,
    result_to_status_line,
)
from ui.utils.constants import EXPERIMENT_TYPES, EXPERIMENT_LABELS, SOLVER_OPTIONS, get_slider_update_for_exp_type


def _build_explanations_html(explanations: dict) -> str:
    """
    Render each anomaly explanation as a collapsible card.

    Returns an empty message when explanations is empty or None.
    Each card shows the anomaly index as a header and the explanation text as body.
    Uses inline styles compatible with APP_CSS.
    """
    if not explanations:
        return '<p class="status-info">No explanations generated (LLM not used or no anomalies).</p>'

    cards = []
    for idx, text in sorted(explanations.items()):
        cards.append(
            f'<div style="border:1px solid #334155; border-radius:6px; '
            f'padding:12px 16px; margin-bottom:10px;">'
            f'<div style="color:#0EA5E9; font-size:.75rem; font-weight:700; '
            f'text-transform:uppercase; letter-spacing:.08em; margin-bottom:6px;">'
            f'Anomaly #{idx}</div>'
            f'<div style="color:#CBD5E1; line-height:1.6;">{text}</div>'
            f'</div>'
        )
    return "\n".join(cards)


def build_detection_tab() -> None:
    """
    Build and wire Tab 1 inside the active gr.Blocks context.

    Layout:
        gr.Row
          Left column (controls):
            mode_radio              — Built-in | Custom Data
            builtin_panel (group):
              exp_type_dropdown
              n_slider
              anomaly_rate_slider
              seed_number
              inject_global_check
              solver_dropdown
              explain_check
            custom_panel (group):
              csv_file_upload
              experiment_type_for_gen  (optional, for synthetic data)
              description_text
              rules_text
              solver_dropdown_custom
              explain_check_custom
              advanced_accordion:
                n_slider_custom
                anomaly_rate_slider_custom
                seed_number_custom
                inject_global_check_custom
            run_button
            status_strip (small gr.HTML below button)

          Right column (results):
            [results panel from build_results_panel()]

    State:
        pipeline_state : gr.State(None)  — holds the last PipelineResult
    """

    pipeline_state = gr.State(None)  # persists the last PipelineResult

    with gr.Row(equal_height=False):

        # ── LEFT PANEL: Controls ─────────────────────────────────────────
        with gr.Column(scale=1, min_width=320):

            gr.HTML('<div class="section-header">⚗ Detection Mode</div>')

            mode_radio = gr.Radio(
                choices=["Built-in Experiment", "Custom Data (LLM Pipeline)"],
                value="Built-in Experiment",
                label="Mode",
                info="Built-in uses template rules without LLM. "
                     "Custom Data requires a configured LLM provider.",
            )

            # ── MODE A: Built-in ─────────────────────────────────────────
            with gr.Group(visible=True) as builtin_panel:
                gr.HTML('<div class="section-header">Built-in Template</div>')

                exp_type_dropdown = gr.Dropdown(
                    choices=[
                        (EXPERIMENT_LABELS[t], t) for t in EXPERIMENT_TYPES
                    ],
                    value="ms1",
                    label="Experiment Type",
                )

                template_info = gr.HTML("")  # shows rule count + description
                # Updated when exp_type_dropdown changes (callback A1)

                with gr.Row():
                    n_slider = gr.Slider(
                        minimum=50, maximum=500, step=10, value=150,
                        label="Dataset Size (n)",
                    )
                    anomaly_rate_slider = gr.Slider(
                        minimum=0.01, maximum=0.99, step=0.01, value=0.10,
                        label="Anomaly Rate",
                    )

                with gr.Row():
                    seed_number = gr.Number(value=42, label="Random Seed", precision=0, minimum=0, maximum=4294967295)
                    inject_global_check = gr.Checkbox(
                        value=False, label="Inject Global Anomalies"
                    )

                with gr.Row():
                    solver_dropdown = gr.Dropdown(
                        choices=SOLVER_OPTIONS, value="hybrid", label="Solver"
                    )
                    explain_check = gr.Checkbox(
                        value=False,
                        label="LLM Explanations",
                        info="Requires a configured LLM provider",
                    )

            # ── MODE B: Custom Data (LLM Pipeline) ───────────────────────
            with gr.Group(visible=False) as custom_panel:
                gr.HTML('<div class="section-header">Custom Data</div>')

                csv_file_upload = gr.File(
                    label="Upload CSV Dataset",
                    file_types=[".csv"],
                )

                # ── Checkbox to toggle synthetic generation ──────────────
                generate_data_check = gr.Checkbox(
                    label="Generate synthetic data (if no CSV uploaded)",
                    value=False,
                )

                # ── Synthetic group (hidden by default) ──────────────────
                with gr.Group(visible=False) as synth_group:
                    experiment_type_gen = gr.Dropdown(
                        choices=[(EXPERIMENT_LABELS[t], t) for t in EXPERIMENT_TYPES],
                        value=None,
                        label="Generate Synthetic Data",
                        allow_custom_value=False,
                    )

                    with gr.Accordion("Advanced Generation Options", open=False):
                        with gr.Row():
                            n_slider_custom = gr.Slider(
                                minimum=50, maximum=500, step=10, value=150,
                                label="Dataset Size (n, if generating)",
                            )
                            anomaly_rate_custom = gr.Slider(
                                minimum=0.01, maximum=0.99, step=0.01, value=0.10,
                                label="Anomaly Rate (if generating)",
                            )
                        with gr.Row():
                            seed_custom = gr.Number(value=42, label="Seed", precision=0, minimum=0, maximum=4294967295)
                            inject_global_custom = gr.Checkbox(
                                value=False, label="Inject Global Anomalies"
                            )
                
                # ── Toggle synthetic group visibility ──────────────────────
                generate_data_check.change(
                    fn=lambda x: gr.update(visible=x),
                    inputs=[generate_data_check],
                    outputs=[synth_group],
                    )

                # Description and rules (always visible)
                description_text = gr.Textbox(
                    label="Experiment Description",
                    placeholder=(
                        "Describe your experiment: technique, instrument, "
                        "expected value ranges, data format…"
                    ),
                    lines=4,
                )

                rules_text = gr.Textbox(
                    label="Quality Rules (natural language, one per line)",
                    placeholder=(
                        "m/z values must be between 100 and 1000 Da.\n"
                        "Signal-to-noise ratio should be greater than 10.\n"
                        "Retention time must increase monotonically."
                    ),
                    lines=5,
                )

                with gr.Row():
                    solver_dropdown_custom = gr.Dropdown(
                        choices=SOLVER_OPTIONS, value="hybrid", label="Solver"
                    )
                    explain_check_custom = gr.Checkbox(
                        value=True,
                        label="LLM Explanations",
                        info="Strongly recommended for custom data",
                    )

            # ── Run button ────────────────────────────────────────────────
            run_btn = gr.Button("▶  Run Detection", variant="primary", size="lg")
            run_status = gr.HTML(
                '<p class="status-info">Ready.</p>',
                label="Run Status",
            )

        # ── RIGHT PANEL: Results ─────────────────────────────────────────
        with gr.Column(scale=2):
            rp = build_results_panel()

    # ════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    # ── A0: Show/hide panels on mode change ───────────────────────────
    def on_mode_change(mode: str):
        """Toggle built-in vs custom panel visibility."""
        is_builtin = (mode == "Built-in Experiment")
        return (
            gr.update(visible=is_builtin),   # builtin_panel
            gr.update(visible=not is_builtin) # custom_panel
        )

    mode_radio.change(
        fn=on_mode_change,
        inputs=[mode_radio],
        outputs=[builtin_panel, custom_panel],
    )

    # ── A1: Update template info when experiment type changes ─────────
    def on_exp_type_change(exp_type: str) -> Tuple[str, dict[str, Any]]:
        """
        Fetch template from backend, return HTML snippet with:
            - experiment description (first 200 chars)
            - number of rules
            - list of rule descriptions (bullet list)
        """
        try:
            tmpl = get_backend().get_experiment_template(exp_type)
            rule_bullets = "".join(
                f"<li>{r}</li>" for r in tmpl.natural_language_rules
            )
            return (
                f'<div style="background:#1E293B; border-radius:6px; '
                f'padding:12px; font-size:.8rem; color:#94A3B8;">'
                f'<b style="color:#0EA5E9;">{len(tmpl.rules)} rules loaded:</b>'
                f'<ul style="margin:6px 0 0 16px;">{rule_bullets}</ul>'
                f'</div>'
            ), gr.update(**get_slider_update_for_exp_type(exp_type))
        except Exception as e:
            return f'<p class="status-err">Could not load template: {e}</p>', gr.update(**get_slider_update_for_exp_type(exp_type))

    exp_type_dropdown.change(
        fn=on_exp_type_change,
        inputs=[exp_type_dropdown],
        outputs=[template_info, n_slider],
    )

    # ── Combined Run callback (handles both built-in and custom) ──────
    def on_run(
        mode,
        exp_type,
        n,
        anomaly_rate,
        seed,
        inject_global,
        solver,
        explain,
        csv_file,
        exp_type_gen,
        description,
        rules_text,
        solver_custom,
        explain_custom,
        n_custom,
        anomaly_rate_custom,
        seed_custom,
        inject_global_custom,
        use_gen_in_user_defined_exp,
        progress=gr.Progress(),
    ):
        """
        Execute the appropriate detection function based on the mode.

        All inputs from both panels are passed; we use the mode to decide
        which set of parameters to use.

        Yields updates for all result panel components and pipeline_state.
        """
        # 1. Reset panel
        yield (
            gr.update(value='<p class="status-info">⏳ Running detection…</p>'),
            gr.update(value='<p class="status-info">⏳ Running…</p>'),
            gr.update(value='<p class="status-info">…</p>'),
            gr.update(value=None),
            gr.update(value=None),
            gr.update(value=None),
            gr.update(value='<p class="status-info">…</p>'),
            None,  # pipeline_state
        )

        if mode == "Built-in Experiment":
            # ── Built-in mode ─────────────────────────────────────────────
            result, err = safe_run_basic_experiment(
                experiment_type=exp_type,
                solver_name=solver,
                n=int(n),
                anomaly_rate=anomaly_rate,
                seed=int(seed),
                inject_global=inject_global,
                explain=explain,
            )
        else:
            # ── Custom / LLM mode ────────────────────────────────────────
            # Determine data source: CSV or synthetic generation
            csv_path = csv_file.name if csv_file else None
            exp_type_for_gen = exp_type_gen if exp_type_gen and use_gen_in_user_defined_exp else None
            # Use custom panel's parameters
            n_used = n_custom if n_custom is not None else n
            anomaly_rate_used = anomaly_rate_custom if anomaly_rate_custom is not None else anomaly_rate
            seed_used = seed_custom if seed_custom is not None else int(seed)
            inject_global_used = inject_global_custom if inject_global_custom is not None else inject_global

            result, err = safe_run_full_pipeline(
                description=description,
                rules_text=rules_text,
                csv_path=csv_path,
                experiment_type=exp_type_for_gen,
                solver_name=solver_custom,
                n=int(n_used),
                anomaly_rate=anomaly_rate_used,
                seed=int(seed_used),
                inject_global=inject_global_used,
                explain=explain_custom,
            )

        if err or result is None:
            error_html = f'<p class="status-err">✗ {err or "Unable to complete anomaly detection"}</p>'
            yield (
                gr.update(value=error_html),
                gr.update(value=error_html),
                gr.update(value='<p class="status-info">—</p>'),
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value='<p class="status-info">—</p>'),
                None,
            )
            return

        # 3. Build display data
        ar   = result.anomaly_result
        spec = result.experiment_spec

        status_line = result_to_status_line(
            n_anomalies=len(ar.anomalies),
            elapsed=ar.elapsed_seconds,
            solver_used=ar.solver_used,
            feasible=result.eval_metrics.feasible if result.eval_metrics else None,
        )
        status_html    = f'<p class="status-ok">✓ {status_line}</p>'
        metrics_html   = build_metrics_html(result.eval_metrics)
        preview_df     = measurements_preview_dataframe(
                             spec.measurements, anomaly_indices=ar.anomalies
                         )
        anomaly_df     = build_anomaly_df(
                             ar.anomalies, spec.measurements,
                             ar.violations_per_rule, ar.explanations
                         )
        violations_df  = build_violations_df(ar.violations_per_rule, spec.rules)
        expl_html      = _build_explanations_html(ar.explanations)

        run_status_html = f'<p class="status-ok">✓ Done in {ar.elapsed_seconds:.2f}s</p>'

        yield (
            gr.update(value=run_status_html),
            gr.update(value=status_html),
            gr.update(value=metrics_html),
            gr.update(value=preview_df),
            gr.update(value=anomaly_df),
            gr.update(value=violations_df),
            gr.update(value=expl_html),
            result,  # saved in pipeline_state
        )

    # ── Wire the Run button to the combined callback ──────────────────
    run_btn.click(
        fn=on_run,
        inputs=[
            mode_radio,
            exp_type_dropdown,
            n_slider,
            anomaly_rate_slider,
            seed_number,
            inject_global_check,
            solver_dropdown,
            explain_check,
            csv_file_upload,
            experiment_type_gen,
            description_text,
            rules_text,
            solver_dropdown_custom,
            explain_check_custom,
            n_slider_custom,
            anomaly_rate_custom,
            seed_custom,
            inject_global_custom,
            generate_data_check
        ],
        outputs=[
            run_status,
            rp["status_html"],
            rp["metrics_html"],
            rp["data_preview_df"],
            rp["anomaly_df"],
            rp["violations_df"],
            rp["explanations_html"],
            pipeline_state,
        ],
    )

    # ── Download callback ──────────────────────────────────────────────
    def on_download(pipeline_result):
        """
        Save the stored PipelineResult to disk and return the file path
        for gr.File to serve as a download.

        Returns (gr.update for download_file, gr.update for run_status).
        """
        if pipeline_result is None:
            return (
                gr.update(visible=False),
                gr.update(value='<p class="status-err">No result to download.</p>'),
            )
        path, msg = safe_save_results(pipeline_result)
        if path:
            return (
                gr.update(value=path, visible=True),
                gr.update(value=f'<p class="status-ok">✓ {msg}</p>'),
            )
        return (
            gr.update(visible=False),
            gr.update(value=f'<p class="status-err">✗ {msg}</p>'),
        )

    rp["download_btn"].click(
        fn=on_download,
        inputs=[pipeline_state],
        outputs=[rp["download_file"], run_status],
    )