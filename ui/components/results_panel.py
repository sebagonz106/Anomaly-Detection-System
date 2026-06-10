"""
results_panel.py
----------------
Declares the Gradio layout for the detection results right panel.
Must be called inside an active gr.Blocks context.

Usage (inside detection_tab.py):
    with gr.Column():
        rp = build_results_panel()
    # rp["status_html"], rp["metrics_html"], rp["anomaly_df"],
    # rp["violations_df"], rp["explanations_html"], rp["download_btn"]
"""
import gradio as gr

def build_results_panel() -> dict:
    """
    Lay out the results right panel and return component references.

    Layout:
        [Status strip — HTML]
        [Metrics row — HTML]
        [Data Preview accordion]
            gr.DataFrame  (measurements, with anomaly flag column)
        [Anomalies accordion — open by default]
            gr.DataFrame  (anomaly_index | rules_hit | explanation | fields)
        [Rule Violations accordion]
            gr.DataFrame  (rule_id | description | severity | n_violations)
        [Explanations accordion]
            gr.HTML       (scrollable, one block per anomaly)
        [Download JSON button]
        [gr.File — hidden, populated on download]

    Returns:
        {
          "status_html":        gr.HTML,
          "metrics_html":       gr.HTML,
          "data_preview_df":    gr.DataFrame,
          "anomaly_df":         gr.DataFrame,
          "violations_df":      gr.DataFrame,
          "explanations_html":  gr.HTML,
          "download_btn":       gr.Button,
          "download_file":      gr.File,
        }
    """
    status_html = gr.HTML(
        '<p class="status-info">Run an experiment to see results.</p>',
        label="Status",
    )

    metrics_html = gr.HTML(
        '<p class="status-info">No metrics yet.</p>',
        label="Performance Metrics",
    )

    with gr.Accordion("📋 Data Preview", open=False):
        data_preview_df = gr.DataFrame(
            label="Measurements (first 50 rows; anomalies flagged)",
            interactive=False,
            wrap=False,
        )

    with gr.Accordion("🚨 Detected Anomalies", open=True):
        anomaly_df = gr.DataFrame(
            label="Anomaly details",
            interactive=False,
            wrap=True,
        )

    with gr.Accordion("📏 Rule Violations", open=False):
        violations_df = gr.DataFrame(
            label="Violations per rule (clean dataset)",
            interactive=False,
            wrap=False,
        )

    with gr.Accordion("💬 LLM Explanations", open=False):
        explanations_html = gr.HTML(
            '<p class="status-info">LLM explanations appear here after detection.</p>'
        )

    with gr.Row():
        download_btn  = gr.Button("⬇  Save Results to JSON", variant="secondary")
        download_file = gr.File(visible=False, label="result.json")

    return {
        "status_html":       status_html,
        "metrics_html":      metrics_html,
        "data_preview_df":   data_preview_df,
        "anomaly_df":        anomaly_df,
        "violations_df":     violations_df,
        "explanations_html": explanations_html,
        "download_btn":      download_btn,
        "download_file":     download_file,
    }