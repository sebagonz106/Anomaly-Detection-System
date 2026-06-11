"""
app.py
------
Main entry point for the Anomaly Detection System GUI.

Run with:
    python ui/app.py
    # or
    python ui/app.py --port 7860 --share

Initialises the singleton backend (via backend_bridge.get_backend()),
then assembles all tabs and launches the Gradio server.
"""

import argparse
import gradio as gr
from pathlib import Path
import sys

# ── Path bootstrap ─────────────────────────────────────────────────────────
_GUI_DIR     = Path(__file__).parent
_PROJECT_ROOT = _GUI_DIR.parent

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Force backend initialisation early so import errors are caught at startup
from ui.backend_bridge import get_backend
from ui.tabs.detection_tab  import build_detection_tab
from ui.tabs.config_tab     import build_config_tab
from ui.tabs.benchmark_tab  import build_benchmark_tab
from ui.tabs.generation_tab import build_generation_tab
from ui.tabs.inspection_tab import build_inspection_tab
# from ui.tabs.results_viewer_tab import build_results_viewer_tab
from ui.utils.constants     import APP_CSS


def build_app() -> gr.Blocks:
    """
    Assemble the complete Gradio application.

    Returns a fully wired gr.Blocks instance ready to be launched.
    """
    # Theme is now defined in main() and passed to launch()
    with gr.Blocks(
        title="Anomaly Detection System",
    ) as app:

        # ── App header ───────────────────────────────────────────────────
        gr.HTML(
            """
            <div style="display:flex; align-items:center; gap:16px;
                        padding:20px 0 8px 0;">
                <div style="font-size:2rem; line-height:1;">🔬</div>
                <div>
                    <div style="color:#F1F5F9; font-size:1.4rem;
                                font-weight:700; letter-spacing:-.01em;">
                        Anomaly Detection System
                    </div>
                    <div style="color:#64748B; font-size:.8rem;
                                font-family:'JetBrains Mono',monospace;">
                        Mass Spectrometry &amp; Proteomics · CSP · SA · LLM Pipeline
                    </div>
                </div>
            </div>
            """
        )

        # ── Main tabs ────────────────────────────────────────────────────
        with gr.Tabs():

            with gr.TabItem("🧪  Detection"):
                build_detection_tab()

            with gr.TabItem("⚙  Configuration"):
                build_config_tab()

            with gr.TabItem("📊  Benchmark"):
                build_benchmark_tab()

            with gr.TabItem("🧬 Generation"):
                build_generation_tab()

            with gr.TabItem("🔍 Inspection"):
                build_inspection_tab()

            # with gr.TabItem("📂 Results Viewer"):
            #     build_results_viewer_tab()

        # ── Footer ───────────────────────────────────────────────────────
        gr.HTML(
            '<div style="text-align:center; color:#334155; '
            'font-size:.72rem; padding:16px 0;">'
            'Anomaly Detection System · AI &amp; Simulation Course'
            '</div>'
        )

    return app


def main():
    parser = argparse.ArgumentParser(
        description="Launch the Anomaly Detection System GUI."
    )
    parser.add_argument("--port",   type=int, default=7860, help="Server port")
    parser.add_argument("--host",   type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--share",  action="store_true", help="Create a public link")
    parser.add_argument("--debug",  action="store_true", help="Enable Gradio debug mode")
    args = parser.parse_args()

    # Warm up the singleton backend before the server starts
    print("Initialising backend…")
    get_backend()
    print("Backend ready.")

    # Define theme
    try:
        theme = gr.themes.Base(
            primary_hue="sky",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        )
    except AttributeError:
        # Fallback for older Gradio versions
        theme = None

    app = build_app()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        debug=args.debug,
        show_error=True,   # surface Python tracebacks in the UI during development
        theme=theme,
        css=APP_CSS,
    )


if __name__ == "__main__":
    main()