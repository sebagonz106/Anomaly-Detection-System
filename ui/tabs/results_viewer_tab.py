"""
results_viewer_tab.py
---------------------
Tab 6: Results Viewer

Load a previously saved result JSON (from detection or CLI) and display
its contents using the same results panel components (metrics, anomaly table,
violations, explanations).
"""

import json
from types import SimpleNamespace

import gradio as gr
import pandas as pd

from ui.components.results_panel import build_results_panel
from ui.components.metrics_card import build_metrics_html
from ui.utils.formatters import result_to_status_line


def _build_explanations_html(explanations: dict) -> str:
    """Render anomaly explanations as cards."""
    if not explanations:
        return '<p class="status-info">No explanations available.</p>'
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


def build_results_viewer_tab() -> None:
    """
    Build and wire Tab 6 inside the active gr.Blocks context.

    Left column: file upload + load button.
    Right column: results panel (same as detection tab).
    """
    with gr.Row(equal_height=False):

        # ── LEFT: Controls ──────────────────────────────────────────────
        with gr.Column(scale=1, min_width=300):
            gr.HTML('<div class="section-header">📂 Load Result</div>')

            json_file_upload = gr.File(
                label="Upload Result JSON",
                file_types=[".json"],
                type="filepath",
            )

            load_btn = gr.Button("📂 Load Result", variant="primary", size="lg")
            status_html = gr.HTML('<p class="status-info">Upload a JSON result file.</p>')

        # ── RIGHT: Results Panel ────────────────────────────────────────
        with gr.Column(scale=2):
            rp = build_results_panel()

            # Hide the download button (it's for saving, not loading)
            # We can keep it but it won't work; we'll disable it or hide it.
            # We'll hide it because we don't have a PipelineResult to save.
            rp["download_btn"].visible = False
            rp["download_file"].visible = False

    # ════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    def _parse_eval_metrics(data: dict):
        """Convert JSON eval_metrics to a SimpleNamespace for build_metrics_html."""
        if data is None:
            return None
        # The JSON stores eval_metrics as a dict (from asdict)
        return SimpleNamespace(
            precision=data.get("precision", 0.0),
            recall=data.get("recall", 0.0),
            f1=data.get("f1", 0.0),
            min_removal_pct=data.get("min_removal_pct", 0.0),
            feasible=data.get("feasible", True),
            time_seconds=data.get("time_seconds", 0.0),
            iterations=data.get("iterations", 0),
        )

    def on_load(file_path):
        """
        Read JSON, parse, and populate the results panel.
        """
        # Reset panel
        yield (
            gr.update(value='<p class="status-info">⏳ Loading…</p>'),  # status_html (left)
            gr.update(value='<p class="status-info">⏳ Loading…</p>'),  # rp["status_html"]
            gr.update(value='<p class="status-info">…</p>'),  # rp["metrics_html"]
            gr.update(value=None),                            # rp["anomaly_df"]
            gr.update(value=None),                            # rp["violations_df"]
            gr.update(value='<p class="status-info">…</p>'),  # rp["explanations_html"]
            gr.update(value=None),                            # rp["data_preview_df"]
        )

        if file_path is None:
            yield (
                gr.update(value='<p class="status-err">✗ No file selected.</p>'),
                gr.update(value='<p class="status-info">—</p>'),
                gr.update(value='<p class="status-info">—</p>'),
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value='<p class="status-info">—</p>'),
            )
            return

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            yield (
                gr.update(value=f'<p class="status-err">✗ Failed to read JSON: {e}</p>'),  # status_html (left)
                gr.update(value='<p class="status-info">—</p>'),  # rp["status_html"]                 
                gr.update(value='<p class="status-info">…</p>'),  # rp["metrics_html"]
                gr.update(value=None),                            # rp["anomaly_df"]
                gr.update(value=None),                            # rp["violations_df"]
                gr.update(value=None),                            # rp["explanations_html"]
                gr.update(value=None),                            # rp["data_preview_df"]
            )
            return

        # ── Extract data ──────────────────────────────────────────────────
        anomalies = data.get("anomalies", [])
        violations_per_rule = data.get("violations_per_rule", {})
        explanations = {int(k): v for k, v in data.get("explanations", {}).items()}
        solver_used = data.get("solver", "Unknown")
        iterations = data.get("iterations", 0)
        elapsed = data.get("elapsed_seconds", 0.0)
        metrics_dict = data.get("eval_metrics")
        eval_metrics = _parse_eval_metrics(metrics_dict)
        ground_truth = data.get("ground_truth", [])
        # Experiment info (optional)
        exp_info = data.get("experiment", {})
        n_total = exp_info.get("n_measurements", len(anomalies) + 10)  # fallback

        # ── Build status HTML ────────────────────────────────────────────
        status_line = result_to_status_line(
            n_anomalies=len(anomalies),
            elapsed=elapsed,
            solver_used=solver_used,
            feasible=eval_metrics.feasible if eval_metrics else None,
        )
        status_html_val = f'<p class="status-ok">✓ {status_line}</p>'

        # ── Build metrics HTML ───────────────────────────────────────────
        metrics_html_val = build_metrics_html(eval_metrics)

        # ── Build anomaly_df (no measurements, so fields_preview is N/A) ─
        # We'll create a simplified version without fields.
        # For each anomaly, find which rules hit it.
        rule_by_index = {}
        for rule_id, indices in violations_per_rule.items():
            for idx in indices:
                rule_by_index.setdefault(idx, []).append(rule_id)

        rows = []
        for idx in anomalies:
            rules = rule_by_index.get(idx, [])
            rules_str = ", ".join(rules)
            expl = explanations.get(idx, "N/A")
            rows.append({
                "index": idx,
                "rules_hit": rules_str,
                "explanation": expl,
                "fields_preview": "N/A (no measurements stored)",
            })
        anomaly_df = pd.DataFrame(rows)

        # ── Build violations_df ──────────────────────────────────────────
        # Without rule objects, we only have rule_id and indices.
        # We'll create a simple DataFrame.
        viol_rows = []
        for rule_id, indices in violations_per_rule.items():
            n_viol = len(indices)
            sample = ", ".join(str(i) for i in indices[:5])
            if n_viol > 5:
                sample += f" … (+{n_viol-5} more)"
            viol_rows.append({
                "rule_id": rule_id,
                "description": "N/A (not stored)",
                "severity": "N/A",
                "scope": "N/A",
                "n_violations": n_viol,
                "sample_indices": sample,
            })
        viol_df = pd.DataFrame(viol_rows)

        # Sort by n_violations descending
        if not viol_df.empty:
            viol_df = viol_df.sort_values("n_violations", ascending=False)

        # ── Explanations HTML ────────────────────────────────────────────
        expl_html = _build_explanations_html(explanations)

        # ── Update components ────────────────────────────────────────────
        yield (
            gr.update(value=status_html_val),        # status_html (left)
            gr.update(value=status_html_val),        # rp["status_html"]
            gr.update(value=metrics_html_val),       # rp["metrics_html"]
            gr.update(value=anomaly_df),             # rp["anomaly_df"]
            gr.update(value=viol_df),                # rp["violations_df"]
            gr.update(value=expl_html),              # rp["explanations_html"]
            gr.update(value=None),                   # rp["data_preview_df"] (empty)
        )

    load_btn.click(
        fn=on_load,
        inputs=[json_file_upload],
        outputs=[
            status_html,
            rp["status_html"],
            rp["metrics_html"],
            rp["anomaly_df"],
            rp["violations_df"],
            rp["explanations_html"],
            rp["data_preview_df"],
        ],
    )