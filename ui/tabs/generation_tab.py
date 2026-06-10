"""
generation_tab.py
-----------------
Tab 4: Synthetic Data Generation

Generate synthetic data for a chosen experiment type, preview it,
and export as CSV or JSON (with ground truth).
"""

import json
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

from ui.backend_bridge import safe_generate_experiment_data
from ui.utils.formatters import measurements_preview_dataframe
from ui.utils.constants import EXPERIMENT_TYPES, EXPERIMENT_LABELS, get_slider_update_for_exp_type


def build_generation_tab() -> None:
    """
    Build and wire Tab 4 inside the active gr.Blocks context.

    Layout:
        Left column: controls (experiment type, n, anomaly rate, seed, inject global)
        Right column: preview DataFrame + ground truth info + download buttons
    """
    # State to hold the last generated data (measurements, ground_truth)
    gen_state = gr.State(None)

    with gr.Row(equal_height=False):

        # ── LEFT: Controls ──────────────────────────────────────────────
        with gr.Column(scale=1, min_width=300):
            gr.HTML('<div class="section-header">🧬 Data Generation</div>')

            exp_type_dropdown = gr.Dropdown(
                choices=[(EXPERIMENT_LABELS[t], t) for t in EXPERIMENT_TYPES],
                value="ms1",
                label="Experiment Type",
            )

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

            generate_btn = gr.Button("🧬 Generate", variant="primary", size="lg")
            gen_status = gr.HTML('<p class="status-info">Ready.</p>')

        # ── RIGHT: Preview & Downloads ──────────────────────────────────
        with gr.Column(scale=2):
            gr.HTML('<div class="section-header">📋 Preview</div>')

            preview_df = gr.DataFrame(
                label="Measurements (first 50 rows, anomalies flagged)",
                interactive=False,
                wrap=False,
            )

            gt_info = gr.HTML(
                '<p class="status-info">Generate data to see ground‑truth info.</p>'
            )

            with gr.Row():
                dl_csv_btn = gr.Button("⬇  Download CSV", variant="secondary")
                dl_json_btn = gr.Button("⬇  Download JSON", variant="secondary")

            dl_csv_file = gr.File(visible=False, label="dataset.csv")
            dl_json_file = gr.File(visible=False, label="dataset.json")

    # ════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    def on_generate(
        exp_type, n, rate, seed, inject_global,
        progress=gr.Progress(),
    ):
        """Generate data and update preview, ground‑truth info, and state."""
        # Reset state
        yield (
            gr.update(value='<p class="status-info">⏳ Generating…</p>'),
            gr.update(value=None),  # preview_df
            gr.update(value='<p class="status-info">…</p>'),
            None,  # state
        )

        result, err = safe_generate_experiment_data(
            experiment_type=exp_type,
            n=int(n),
            anomaly_rate=rate,
            seed=int(seed),
            inject_global=inject_global,
        )
        if err or result is None:
            yield (
                gr.update(value=f'<p class="status-err">✗ {err or "Unable to generate data"}</p>'),
                gr.update(value=None),
                gr.update(value='<p class="status-info">—</p>'),
                None,
            )
            return

        measurements, ground_truth = result
        n_gt = len(ground_truth)
        preview = measurements_preview_dataframe(
            measurements, max_rows=50, anomaly_indices=ground_truth
        )
        info = (
            f'<p class="status-ok">✓ Generated {len(measurements)} measurements, '
            f'{n_gt} ground‑truth anomalies.</p>'
        )
        # Store full data in state
        state_data = (measurements, ground_truth)

        yield (
            gr.update(value='<p class="status-ok">✓ Done.</p>'),
            gr.update(value=preview),
            gr.update(value=info),
            state_data,
        )

    generate_btn.click(
        fn=on_generate,
        inputs=[
            exp_type_dropdown, n_slider, rate_slider,
            seed_number, inject_global_chk,
        ],
        outputs=[gen_status, preview_df, gt_info, gen_state],
    )

    # ── Download CSV ──────────────────────────────────────────────────────
    def on_dl_csv(state_data):
        """Save measurements as CSV and return file path."""
        if state_data is None:
            return (
                gr.update(visible=False),
                gr.update(value='<p class="status-err">No data to download.</p>'),
            )
        measurements, ground_truth = state_data
        # Build a full DataFrame including anomaly flag
        rows = []
        gt_set = set(ground_truth)
        for m in measurements:
            row = dict(m.fields)
            row["_index"] = m.index
            row["_anomaly"] = m.index in gt_set
            rows.append(row)
        df = pd.DataFrame(rows)
        # Write to temporary file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            df.to_csv(f.name, index=False)
            return (
                gr.update(value=f.name, visible=True),
                gr.update(value='<p class="status-ok">✓ CSV ready for download.</p>'),
            )

    dl_csv_btn.click(
        fn=on_dl_csv,
        inputs=[gen_state],
        outputs=[dl_csv_file, gen_status],
    )

    # ── Download JSON ──────────────────────────────────────────────────────
    def on_dl_json(state_data):
        """Save measurements + ground truth as JSON and return file path."""
        if state_data is None:
            return (
                gr.update(visible=False),
                gr.update(value='<p class="status-err">No data to download.</p>'),
            )
        measurements, ground_truth = state_data
        payload = {
            "measurements": [
                {"index": m.index, "fields": m.fields, "raw_row": m.raw_row}
                for m in measurements
            ],
            "ground_truth": ground_truth,
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            return (
                gr.update(value=f.name, visible=True),
                gr.update(value='<p class="status-ok">✓ JSON ready for download.</p>'),
            )

    dl_json_btn.click(
        fn=on_dl_json,
        inputs=[gen_state],
        outputs=[dl_json_file, gen_status],
    )