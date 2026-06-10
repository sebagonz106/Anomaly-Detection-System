"""
Single source of all display labels, palette hex values, and
repeated choice lists and experiments information. 

Data only.
"""

# ── Palette ───────────────────────────────────────────────────────────────
PRIMARY      = "#0EA5E9"   # sky-blue accent (interactive elements)
SURFACE      = "#0F172A"   # slate-900 background
SURFACE_ALT  = "#1E293B"   # slate-800 panel backgrounds
TEXT_MAIN    = "#F1F5F9"   # slate-100 body text
TEXT_DIM     = "#94A3B8"   # slate-400 labels/captions
SUCCESS      = "#22C55E"   # green-500 (feasible / good metrics)
WARNING      = "#F59E0B"   # amber-500 (soft violations)
DANGER       = "#EF4444"   # red-500 (hard violations / errors)
MONO         = "JetBrains Mono, Menlo, monospace"

# ── Experiment types ───────────────────────────────────────────────────────
EXPERIMENT_TYPES = ["ms1", "dda", "proteomics", "isotope"]

EXPERIMENT_LABELS = {
    "ms1":        "MS1 — Survey Scan",
    "dda":        "DDA — Peptide Identification",
    "proteomics": "Proteomics — Label-Free Quantification",
    "isotope":    "Isotope Pattern Analysis",
}

# ── Solver names ───────────────────────────────────────────────────────────
SOLVER_OPTIONS = ["hybrid", "sa", "csp"]

# ── Anomaly rate presets ───────────────────────────────────────────────────
ANOMALY_RATE_PRESETS = [0.05, 0.10, 0.20, 0.30]

# ── LLM provider options ───────────────────────────────────────────────────
LLM_PROVIDERS = ["ollama", "anthropic", "openai"]

# ── Custom CSS injected into gr.Blocks ────────────────────────────────────
#   Overrides Gradio's default theme to match the dark scientific palette.
APP_CSS = """
    /* Root tokens */
    :root {
        --primary:     #0EA5E9;
        --surface:     #0F172A;
        --surface-alt: #1E293B;
        --text-main:   #F1F5F9;
        --text-dim:    #94A3B8;
        --success:     #22C55E;
        --warning:     #F59E0B;
        --danger:      #EF4444;
        --radius:      6px;
        --font-mono:   'JetBrains Mono', 'Menlo', monospace;
    }

    /* App shell */
    body, .gradio-container { background: var(--surface) !important; }
    .gr-box, .gr-panel { background: var(--surface-alt) !important;
                        border: 1px solid #334155 !important;
                        border-radius: var(--radius) !important; }

    /* Tab headers */
    .tab-nav button { color: var(--text-dim) !important;
                    font-weight: 500; letter-spacing: .03em; }
    .tab-nav button.selected { color: var(--primary) !important;
                                border-bottom: 2px solid var(--primary) !important; }

    /* Metric cards (injected HTML) */
    .metric-card { background: #1E293B; border: 1px solid #334155;
                border-radius: 8px; padding: 16px 20px; text-align: center; }
    .metric-label { color: #94A3B8; font-size: .75rem; text-transform: uppercase;
                    letter-spacing: .08em; margin-bottom: 4px; }
    .metric-value { color: #F1F5F9; font-size: 2rem; font-weight: 700;
                    font-family: var(--font-mono); }
    .metric-value.good  { color: #22C55E; }
    .metric-value.warn  { color: #F59E0B; }
    .metric-value.bad   { color: #EF4444; }

    /* Anomaly badge */
    .anomaly-badge { display: inline-block; background: #EF4444;
                    color: #fff; border-radius: 4px;
                    padding: 2px 8px; font-size: .8rem;
                    font-family: var(--font-mono); }

    /* Status strip */
    .status-ok   { color: #22C55E; font-weight: 600; }
    .status-err  { color: #EF4444; font-weight: 600; }
    .status-info { color: #94A3B8; }

    /* Section headers */
    .section-header { color: #0EA5E9; font-size: .7rem; font-weight: 700;
                    text-transform: uppercase; letter-spacing: .12em;
                    border-bottom: 1px solid #334155; padding-bottom: 6px;
                    margin-bottom: 12px; }

    /* DataFrame override */
    .gr-dataframe table { font-family: var(--font-mono); font-size: .8rem; }
    """

# ── Experiment type metadata for dynamic slider labels ──────────────────────
EXPERIMENT_TYPE_META = {
    "default": {
        "label": "Dataset size",
        "min": 50,
        "max": 500,
        "step": 10,
        "default": 150,
    },
    "ms1": {
        "label": "Number of peaks",
        "min": 50,
        "max": 500,
        "step": 10,
        "default": 150,
    },
    "dda": {
        "label": "Number of Peptide-Spectrum Matchs",
        "min": 50,
        "max": 500,
        "step": 10,
        "default": 200,
    },
    "proteomics": {
        "label": "Number of proteins",
        "min": 5,
        "max": 100,
        "step": 5,
        "default": 50,
    },
    "isotope": {
        "label": "Number of compounds",
        "min": 5,
        "max": 100,
        "step": 5,
        "default": 30,
    },
}

def get_slider_update_for_exp_type(exp_type: str) -> dict:
    """
    Return a dict suitable for gr.update() to change a slider's label, min, max, etc.
    """
    meta = EXPERIMENT_TYPE_META.get(exp_type, EXPERIMENT_TYPE_META["default"])
    return {
        "label": meta["label"],
        "minimum": meta["min"],
        "maximum": meta["max"],
        "step": meta["step"],
        "value": meta["default"],
    }