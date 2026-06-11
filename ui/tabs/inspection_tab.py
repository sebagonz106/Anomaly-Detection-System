"""
inspection_tab.py
-----------------
Tab 5: Rule Violation Inspection

Load a dataset (CSV or synthetic) and inspect rule violations
without running the solver. Shows which rules are violated and
which measurements are flagged.
"""

import gradio as gr
import pandas as pd

from ui.backend_bridge import (
    get_backend,
    safe_load_user_data,
    safe_generate_experiment_data,
    safe_get_experiment_template,
)
from ui.utils.formatters import (
    violations_to_dataframe,
    measurements_preview_dataframe,
)
from ui.utils.constants import EXPERIMENT_TYPES, EXPERIMENT_LABELS, get_slider_update_for_exp_type


def build_inspection_tab() -> None:
    """
    Build and wire Tab 5 inside the active gr.Blocks context.
    """
    with gr.Row(equal_height=False):

        # ── LEFT: Controls ──────────────────────────────────────────────
        with gr.Column(scale=1, min_width=300):
            gr.HTML('<div class="section-header">🔍 Rule Inspection</div>')

            exp_type_dropdown = gr.Dropdown(
                choices=[(EXPERIMENT_LABELS[t], t) for t in EXPERIMENT_TYPES],
                value="ms1",
                label="Experiment Type",
                info="Selects the rule set to apply.",
            )

            mode_radio = gr.Radio(
                choices=["Upload CSV", "Generate Synthetic"],
                value="Generate Synthetic",
                label="Data Source",
            )

            # ── CSV upload panel ──────────────────────────────────────────
            with gr.Group(visible=False) as csv_panel:
                csv_file_upload = gr.File(
                    label="Upload CSV Dataset",
                    file_types=[".csv"],
                )
                delimiter_textbox = gr.Textbox(
                    value=",",
                    label="Delimiter",
                    info="Column separator (e.g., ',' or ';').",
                )

            # ── Synthetic generation panel ──────────────────────────────
            with gr.Group(visible=True) as synthetic_panel:
                with gr.Row():
                    n_slider = gr.Slider(
                        minimum=50, maximum=500, step=10, value=150,
                        label="Dataset Size (n)",
                    )
                    rate_slider = gr.Slider(
                        minimum=0.01, maximum=0.99, step=0.01, value=0.10,
                        label="Anomaly Rate",
                    )

                def on_exp_type_change(exp_type: str):
                    return gr.update(**get_slider_update_for_exp_type(exp_type))

                exp_type_dropdown.change(
                    fn=on_exp_type_change,
                    inputs=[exp_type_dropdown],
                    outputs=[n_slider],
                )

                with gr.Row():
                    seed_number = gr.Number(value=42, label="Random Seed", precision=0, minimum=0, maximum=4294967295)
                    inject_global_chk = gr.Checkbox(
                        value=False, label="Inject Global Anomalies",
                    )

            inspect_btn = gr.Button("🔍 Inspect Violations", variant="primary", size="lg")
            status_html = gr.HTML('<p class="status-info">Ready.</p>')

        # ── RIGHT: Results ──────────────────────────────────────────────
        with gr.Column(scale=2):
            gr.HTML('<div class="section-header">📋 Violations</div>')

            violations_df = gr.DataFrame(
                label="Per‑rule violation summary",
                interactive=False,
                wrap=False,
            )

            flagged_preview_df = gr.DataFrame(
                label="Flagged measurements preview (all violating indices)",
                interactive=False,
                wrap=False,
            )

    # ════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    def on_mode_change(mode: str):
        """Toggle visibility of CSV vs synthetic panels."""
        is_csv = (mode == "Upload CSV")
        return (
            gr.update(visible=is_csv),      # csv_panel
            gr.update(visible=not is_csv),  # synthetic_panel
        )

    mode_radio.change(
        fn=on_mode_change,
        inputs=[mode_radio],
        outputs=[csv_panel, synthetic_panel],
    )

    def on_inspect(
        mode, csv_file, delimiter, exp_type,
        n, rate, seed, inject_global,
    ):
        """
        Load or generate data, apply rules, and return violation summary
        and flagged preview.
        """
        # Reset tables
        yield (
            gr.update(value='<p class="status-info">⏳ Inspecting…</p>'),
            gr.update(value=None),
            gr.update(value=None),
        )

        # ── 1. Load / generate data ──────────────────────────────────────
        if mode == "Upload CSV":
            if csv_file is None:
                yield (
                    gr.update(value='<p class="status-err">✗ Please upload a CSV file.</p>'),
                    gr.update(value=None),
                    gr.update(value=None),
                )
                return
            measurements, err = safe_load_user_data(csv_file.name, delimiter=delimiter or ",")
            if err or measurements is None:
                yield (
                    gr.update(value=f'<p class="status-err">✗ {err or "Unable to perform inspection: Data load failed"}</p>'),
                    gr.update(value=None),
                    gr.update(value=None),
                )
                return
        else:  # Generate Synthetic
            result, err = safe_generate_experiment_data(
                experiment_type=exp_type,
                n=int(n),
                anomaly_rate=rate,
                seed=int(seed),
                inject_global=inject_global,
            )
            if err or not result:
                yield (
                    gr.update(value=f'<p class="status-err">✗ {err or "Unable to perform inspection: Data generation failed"}</p>'),
                    gr.update(value=None),
                    gr.update(value=None),
                )
                return
            measurements, _ = result  # ground_truth not needed for inspection

        # ── 2. Load template and build spec ──────────────────────────────
        template, err = safe_get_experiment_template(exp_type)
        if err or template is None:
            yield (
                gr.update(value=f'<p class="status-err">✗ {err  or "Unable to perform inspection: Experiment template load failed"}</p>'),
                gr.update(value=None),
                gr.update(value=None),
            )
            return

        backend = get_backend()
        spec = backend._build_spec_from_template(template, measurements)

        # ── 3. Get violations ─────────────────────────────────────────────
        violations = backend.get_violations_summary(spec)

        # ── 4. Build DataFrames ──────────────────────────────────────────
        viol_df = violations_to_dataframe(violations, spec.rules)
        # Collect all violating indices
        all_violating_indices = sorted(set().union(*violations.values()))
        flagged_preview = measurements_preview_dataframe(
            measurements,
            max_rows=50,
            anomaly_indices=all_violating_indices,
        )

        status_msg = (
            f'✓ Inspected {len(measurements)} measurements, '
            f'{len(all_violating_indices)} flagged by rules.'
        )
        yield (
            gr.update(value=f'<p class="status-ok">{status_msg}</p>'),
            gr.update(value=viol_df),
            gr.update(value=flagged_preview),
        )

    inspect_btn.click(
        fn=on_inspect,
        inputs=[
            mode_radio,
            csv_file_upload,
            delimiter_textbox,
            exp_type_dropdown,
            n_slider,
            rate_slider,
            seed_number,
            inject_global_chk,
        ],
        outputs=[status_html, violations_df, flagged_preview_df],
    )