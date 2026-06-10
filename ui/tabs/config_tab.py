"""
config_tab.py
-------------
Tab 2: Configuration

Sections (gr.Accordion):
    LLM Provider
        provider (dropdown: ollama / anthropic / openai)
        model    (textbox)
        base_url (textbox, shown only for ollama)
        api_key  (textbox, password, shown for anthropic/openai)
        temperature (slider 0-1)
        timeout_seconds (number)
        max_retries (number)

    Solver
        default (dropdown: hybrid / sa / csp)
        ── SA Parameters ──
        T_initial (number)
        T_final (number)
        cooling (number, 0.9-1.0)
        max_iter (number)
        alpha (number)
        beta (number)
        gamma (number)
        seed (number)
        ── CSP Parameters ──
        max_removals (number)
        ── Hybrid Parameters ──
        time_limit_csp (number)
        max_removals_csp (number)
        plateau_iterations (number)
        restart_temperature_multiplier (number)
        max_restarts (number)

    Generator
        seed (number)
        individual_anomaly_rate (slider)
        global_anomaly_rate (slider)

Actions:
    [Save to config.yaml]  [Reload from disk]
    status strip (gr.HTML)

State: none (config is always fetched fresh from backend)
"""

import gradio as gr
from ui.backend_bridge import get_backend, safe_update_config, safe_reload_config
from ui.utils.constants import LLM_PROVIDERS, SOLVER_OPTIONS


def _load_current_config() -> dict:
    """Fetch the active backend config and return it as a flat dict."""
    return get_backend().config


def build_config_tab() -> None:
    """
    Build and wire Tab 2 inside the active gr.Blocks context.

    Each widget is initialized with the current backend config value.
    The save callback assembles a nested dict from all widget values
    and calls safe_update_config().
    """

    # ── Read initial config ────────────────────────────────────────────
    cfg = _load_current_config()
    llm_cfg  = cfg.get("llm", {})
    llm_p    = llm_cfg.get("params", {})
    sol_cfg  = cfg.get("solver", {})
    sa_cfg   = sol_cfg.get("sa", {})
    csp_cfg  = sol_cfg.get("csp", {})
    hyb_cfg  = sol_cfg.get("hybrid", {})
    sa_kw    = hyb_cfg.get("sa_kwargs", {})
    gen_cfg  = cfg.get("generator", {})

    gr.HTML('<div class="section-header">⚙ System Configuration</div>')
    gr.Markdown(
        "Changes apply immediately when you click **Save**. "
        "The backend singleton is updated in-memory and the file is rewritten. "
        "Use **Reload** to discard in-memory edits and re-read the file."
    )

    # ── LLM Provider ──────────────────────────────────────────────────
    with gr.Accordion("🤖 LLM Provider", open=True):
        with gr.Row():
            llm_provider = gr.Dropdown(
                choices=LLM_PROVIDERS,
                value=llm_cfg.get("provider", "ollama"),
                label="Provider",
            )
            llm_model = gr.Textbox(
                value=llm_p.get("model", "llama3.2"),
                label="Model Name",
                placeholder="llama3.2 / claude-sonnet-4-6 / gpt-4o-mini",
            )
        with gr.Row():
            llm_base_url = gr.Textbox(
                value=llm_p.get("base_url", "http://localhost:11434"),
                label="Base URL (Ollama only)",
                placeholder="http://localhost:11434",
            )
            llm_api_key = gr.Textbox(
                value=llm_p.get("api_key", ""),
                label="API Key (Anthropic / OpenAI)",
                type="password",
                placeholder="sk-ant-…  /  sk-…",
            )
        with gr.Row():
            llm_temperature = gr.Slider(
                minimum=0.0, maximum=1.0, step=0.05,
                value=llm_p.get("temperature", 0.1),
                label="Temperature",
                info="Lower = more deterministic JSON output",
            )
            llm_timeout = gr.Number(
                value=llm_p.get("timeout_seconds", 120),
                label="Timeout (seconds)",
                precision=0,
            )
            llm_retries = gr.Number(
                value=llm_p.get("max_retries", 3),
                label="Max Retries",
                precision=0,
            )

    # ── Solver ────────────────────────────────────────────────────────
    with gr.Accordion("🔧 Solver Settings", open=True):

        solver_default = gr.Dropdown(
            choices=SOLVER_OPTIONS,
            value=sol_cfg.get("default", "hybrid"),
            label="Default Solver",
        )

        with gr.Accordion("SA (Simulated Annealing) Parameters", open=False):
            with gr.Row():
                sa_T_initial = gr.Number(value=sa_cfg.get("T_initial", 1.0),
                                          label="T_initial", precision=4)
                sa_T_final   = gr.Number(value=sa_cfg.get("T_final", 0.001),
                                          label="T_final", precision=6)
                sa_cooling   = gr.Number(value=sa_cfg.get("cooling", 0.995),
                                          label="Cooling", precision=4)
            with gr.Row():
                sa_max_iter  = gr.Number(value=sa_cfg.get("max_iter", 250000),
                                          label="Max Iterations", precision=0)
                sa_alpha     = gr.Number(value=sa_cfg.get("alpha", 100.0),
                                          label="α (hard weight)", precision=1)
                sa_beta      = gr.Number(value=sa_cfg.get("beta", 10.0),
                                          label="β (soft weight)", precision=1)
                sa_gamma     = gr.Number(value=sa_cfg.get("gamma", 1.0),
                                          label="γ (removal weight)", precision=2)

        with gr.Accordion("CSP Parameters", open=False):
            csp_max_removals = gr.Number(
                value=csp_cfg.get("max_removals", 50),
                label="Max Removals (safety limit)",
                precision=0,
            )

        with gr.Accordion("Hybrid Parameters", open=False):
            with gr.Row():
                hyb_time_limit    = gr.Number(
                    value=hyb_cfg.get("time_limit_csp", 15),
                    label="CSP Time Limit (s)", precision=1)
                hyb_max_rem_csp   = gr.Number(
                    value=hyb_cfg.get("max_removals_csp", 50),
                    label="CSP Max Removals", precision=0)
            with gr.Row():
                hyb_plateau       = gr.Number(
                    value=hyb_cfg.get("plateau_iterations", 500),
                    label="Plateau Iterations", precision=0)
                hyb_restarts      = gr.Number(
                    value=hyb_cfg.get("max_restarts", 3),
                    label="Max Restarts", precision=0)
                hyb_T_mult        = gr.Number(
                    value=hyb_cfg.get("restart_temperature_multiplier", 2.0),
                    label="Restart T Multiplier", precision=2)

    # ── Generator ────────────────────────────────────────────────────
    with gr.Accordion("🧬 Generator Settings", open=False):
        with gr.Row():
            gen_seed = gr.Number(
                value=gen_cfg.get("seed", 16),
                label="Default Seed",
                precision=0,
            )
            gen_ind_rate = gr.Slider(
                minimum=0.01, maximum=0.50, step=0.01,
                value=gen_cfg.get("individual_anomaly_rate", 0.25),
                label="Default Individual Anomaly Rate",
            )
            gen_glob_rate = gr.Slider(
                minimum=0.01, maximum=0.50, step=0.01,
                value=gen_cfg.get("global_anomaly_rate", 0.20),
                label="Default Global Anomaly Rate",
            )

    # ── Action buttons + status ──────────────────────────────────────
    with gr.Row():
        save_btn   = gr.Button("💾  Save to config.yaml", variant="primary")
        reload_btn = gr.Button("🔄  Reload from Disk",   variant="secondary")

    cfg_status = gr.HTML('<p class="status-info">No changes made yet.</p>')

    # ════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    def on_save(
        provider, model, base_url, api_key, temperature, timeout, retries,
        default_solver,
        t_init, t_final, cooling, max_iter, alpha, beta, gamma,
        csp_max_rem,
        hyb_tl, hyb_mr, hyb_plateau, hyb_restarts, hyb_tmult,
        gen_seed_val, gen_ind, gen_glob,
    ) -> str:
        """
        Assemble a nested config dict from all widget values and call
        safe_update_config(). Returns status HTML.

        The nested structure mirrors config.yaml exactly so _deep_merge
        in the backend can apply it correctly.
        """
        updates = {
            "llm": {
                "provider": provider,
                "params": {
                    "model": model,
                    "base_url": base_url,
                    "api_key": api_key,
                    "temperature": temperature,
                    "timeout_seconds": int(timeout),
                    "max_retries": int(retries),
                },
            },
            "solver": {
                "default": default_solver,
                "sa": {
                    "T_initial": t_init,
                    "T_final":   t_final,
                    "cooling":   cooling,
                    "max_iter":  int(max_iter),
                    "alpha": alpha, "beta": beta, "gamma": gamma,
                },
                "csp": {"max_removals": int(csp_max_rem)},
                "hybrid": {
                    "time_limit_csp": hyb_tl,
                    "max_removals_csp": int(hyb_mr),
                    "plateau_iterations": int(hyb_plateau),
                    "max_restarts": int(hyb_restarts),
                    "restart_temperature_multiplier": hyb_tmult,
                },
            },
            "generator": {
                "seed": int(gen_seed_val),
                "individual_anomaly_rate": gen_ind,
                "global_anomaly_rate": gen_glob,
            },
        }
        ok, msg = safe_update_config(updates)
        css_class = "status-ok" if ok else "status-err"
        icon = "✓" if ok else "✗"
        return f'<p class="{css_class}">{icon} {msg}</p>'

    save_btn.click(
        fn=on_save,
        inputs=[
            llm_provider, llm_model, llm_base_url, llm_api_key,
            llm_temperature, llm_timeout, llm_retries,
            solver_default,
            sa_T_initial, sa_T_final, sa_cooling, sa_max_iter,
            sa_alpha, sa_beta, sa_gamma,
            csp_max_removals,
            hyb_time_limit, hyb_max_rem_csp, hyb_plateau,
            hyb_restarts, hyb_T_mult,
            gen_seed, gen_ind_rate, gen_glob_rate,
        ],
        outputs=[cfg_status],
    )

    def on_reload() -> tuple:
        """
        Call safe_reload_config() and return updated values for every widget.

        Returns a tuple matching the widget list in outputs= (one value per widget).
        Widget order must match the outputs= list exactly.
        """
        cfg, msg = safe_reload_config()
        ok = cfg is not None
        if not ok:
            status = f'<p class="status-err">✗ {msg}</p>'
            # Return gr.update() (no-op) for all widgets
            no_ops = [gr.update()] * 23  # one per widget
            return (*no_ops, status)

        llm  = cfg.get("llm", {})
        lp   = llm.get("params", {})
        sol  = cfg.get("solver", {})
        sa   = sol.get("sa", {})
        csp  = sol.get("csp", {})
        hyb  = sol.get("hybrid", {})
        gen  = cfg.get("generator", {})

        status = f'<p class="status-ok">✓ {msg}</p>'
        return (
            gr.update(value=llm.get("provider", "ollama")),
            gr.update(value=lp.get("model", "llama3.2")),
            gr.update(value=lp.get("base_url", "http://localhost:11434")),
            gr.update(value=lp.get("api_key", "")),
            gr.update(value=lp.get("temperature", 0.1)),
            gr.update(value=lp.get("timeout_seconds", 120)),
            gr.update(value=lp.get("max_retries", 3)),
            gr.update(value=sol.get("default", "hybrid")),
            gr.update(value=sa.get("T_initial", 1.0)),
            gr.update(value=sa.get("T_final", 0.001)),
            gr.update(value=sa.get("cooling", 0.995)),
            gr.update(value=sa.get("max_iter", 250000)),
            gr.update(value=sa.get("alpha", 100.0)),
            gr.update(value=sa.get("beta", 10.0)),
            gr.update(value=sa.get("gamma", 1.0)),
            gr.update(value=csp.get("max_removals", 50)),
            gr.update(value=hyb.get("time_limit_csp", 15)),
            gr.update(value=hyb.get("max_removals_csp", 50)),
            gr.update(value=hyb.get("plateau_iterations", 500)),
            gr.update(value=hyb.get("max_restarts", 3)),
            gr.update(value=hyb.get("restart_temperature_multiplier", 2.0)),
            gr.update(value=gen.get("seed", 16)),
            gr.update(value=gen.get("individual_anomaly_rate", 0.25)),
            gr.update(value=gen.get("global_anomaly_rate", 0.20)),
            status,
        )

    reload_btn.click(
        fn=on_reload,
        inputs=[],
        outputs=[
            llm_provider, llm_model, llm_base_url, llm_api_key,
            llm_temperature, llm_timeout, llm_retries,
            solver_default,
            sa_T_initial, sa_T_final, sa_cooling, sa_max_iter,
            sa_alpha, sa_beta, sa_gamma,
            csp_max_removals,
            hyb_time_limit, hyb_max_rem_csp, hyb_plateau,
            hyb_restarts, hyb_T_mult,
            gen_seed, gen_ind_rate, gen_glob_rate,
            cfg_status,
        ],
    )