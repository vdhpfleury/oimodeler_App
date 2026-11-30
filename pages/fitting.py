# pages/fitting.py
"""
Page "Fitting" – Random search, χ² minimization, Emcee MCMC.

Dépendances :
    services/data_service.py  → get_oim(), get_registry(), load_oifits()
    services/jobs.py          → submit_fit_job(), poll_job(), collect_result()
                                 (background execution — see _run_fit_button()
                                 below; a fit never runs inline in this
                                 script's thread, see docs/security_audit_
                                 2026-09.md V7)
    core/fit_worker.py        → run_job() (the actual oimodeler-specific
                                 worker entry point), reconstruct_chi2()/
                                 _grid()/_emcee(), compute_initial()
    core/component.py         → ComponentConfig
    core/model_builder.py     → build_oim_model(), decompose_model_flux(),
                                 extract_model_image()
    core/results.py           → get_result_df(), update_model_from_fit()
    core/code_generator.py    → generate_fitting_code()
    components/plots.py       → plot_flux_decomposition(), copy_axes_lines(),
                                 safe_pyplot()
"""
from __future__ import annotations

import copy
import logging
import re
import uuid

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import streamlit as st

from services.data_service import get_oim, get_registry, get_active_data
from services.activity_log import log_event, get_log_text
from services.storage import session_dir, resolve_selected_paths
from services import jobs
from config.constants import (
    FITTABLE_DATA_TYPES, MAX_EMCEE_WALKERS, MAX_EMCEE_STEPS,
    MAX_GRID_AXIS_POINTS, MAX_GRID_POINTS,
)
from core.component import ComponentConfig
from core.model_builder import (
    build_oim_model,
    decompose_model_flux,
    extract_model_image,
    apply_normalizations,
)
import core.fit_worker as fit_worker
from core.results import get_result_df, update_model_from_fit, build_results_zip
from core.code_generator import generate_fitting_code
from core.model_export import model_to_txt
from core.validation import num, choice, choices, InvalidInput
from components.plots import plot_flux_decomposition, copy_axes_lines, safe_pyplot
from components.flash import queue_flash, show_pending_flash
from components.memo import memoize

logger = logging.getLogger(__name__)

# Sensible default Y-axis range per FITTABLE_DATA_TYPES entry, used when
# generating a per-data-type results plot (Emcee's "Data vs model" tab).
# None means "let matplotlib auto-scale" — FLUXDATA's scale varies too
# much across datasets/instruments to guess a shared default.
_DEFAULT_Y_RANGE: dict[str, tuple[float, float] | None] = {
    "VIS2DATA": (0.0, 1.0),
    "VISAMP":   (0.0, 1.0),
    "T3AMP":    (0.0, 1.0),
    "VISPHI":   (-15.0, 15.0),
    "T3PHI":    (-15.0, 15.0),
    "FLUXDATA": None,
}


# ═══════════════════════════════════════════════════════════════════════════
# Ajustements en arrière-plan (services/jobs.py + core/fit_worker.py)
# ═══════════════════════════════════════════════════════════════════════════
#
# All four methods below submit their fit to a separate, isolated process
# (services/jobs.py) instead of running it inline in this script's thread —
# see docs/security_audit_2026-09.md V7. `_run_fit_button()` is the one
# place that talks to services/jobs.py; each `_render_*()` function below
# only supplies what's specific to its method: the button label, a job_key
# (its own st.session_state slot for the in-flight job handle), the
# picklable `params` dict core/fit_worker.run_job() needs to rebuild
# data/model/fitter from scratch inside the worker process (oimData holds
# an open file handle and isn't picklable — see core/fit_worker.py's
# module docstring), and an `on_done(handle, payload)` callback that turns
# the worker's plain-data result payload into this method's usual
# `st.session_state.<method>_result`, exactly as if the fit had just
# finished running inline. Everything below that point (results tables,
# plots, save/download buttons) is untouched.

def _run_fit_button(label: str, job_key: str, kind: str, build_params,
                    on_done, start_detail: str) -> None:
    """Renders a "Run" button plus, once clicked, a live-progress panel for
    one background fit job — shared by all four methods below.

    build_params() : called only on click; returns the picklable `params`
        dict for core/fit_worker.run_job(), or None to abort silently (the
        caller having already shown its own st.warning/st.error). May
        raise InvalidInput/jobs.JobRejected — shown as a warning here.
    on_done(handle, payload) : called once, from the polling fragment,
        when the job reaches state "done" — must set this method's
        st.session_state.<method>_result (or equivalent) and its own
        log_event("Fit run completed", ...) / st.balloons().
    """
    error_key = f"{job_key}_error"
    pending_error = st.session_state.pop(error_key, None)
    if pending_error:
        st.error(pending_error)

    running = st.session_state.get(job_key) is not None

    if st.button(label, type="primary", use_container_width=True, disabled=running):
        try:
            jobs.check_cooldown(st.session_state)
            params = build_params()
        except (InvalidInput, jobs.JobRejected) as exc:
            st.warning(str(exc))
            params = None

        if params is not None:
            job_id = uuid.uuid4().hex
            job_dir = session_dir() / f"job_{job_id}"
            try:
                handle = jobs.submit_fit_job(
                    target=fit_worker.run_job, args=(kind, params),
                    job_dir=job_dir, job_id=job_id,
                )
            except jobs.JobRejected as exc:
                st.warning(str(exc))
            except Exception as exc:
                # Last-resort net: jobs.submit_fit_job() already turns its
                # own known failure modes (picklability, process.start())
                # into JobRejected above, but anything that still escapes
                # here must not be allowed to crash the whole script run —
                # that kills the entire page (no error message, no
                # progress UI, nothing) instead of leaving this one method
                # in a recoverable "Run" state.
                logger.exception("Fit job submission failed unexpectedly (kind=%s)", kind)
                st.error(f"Could not start this fit: {exc}")
                log_event("Fit run failed", f"{kind}: submission error: {exc}")
            else:
                handle["params"] = params
                st.session_state[job_key] = handle
                log_event("Fit run started", start_detail)
                st.rerun()

    if st.session_state.get(job_key) is None:
        return

    @st.fragment(run_every=1.5)
    def _poll_job() -> None:
        handle = st.session_state.get(job_key)
        if handle is None:
            return
        status = jobs.poll_job(handle)
        state = status.get("state", "queued")

        if state in ("queued", "running"):
            st.progress(min(max(status.get("progress") or 0.0, 0.0), 1.0))
            st.caption(status.get("message") or "Running…")
            return

        jobs.release_job(handle)
        st.session_state[job_key] = None

        if state == "done":
            try:
                payload = jobs.collect_result(handle)
                on_done(handle, payload)
            except Exception as exc:
                logger.exception("Fit job finalization failed (kind=%s)", kind)
                st.session_state[error_key] = f"Error: {exc}"
                log_event("Fit run failed", f"{kind}: {exc}")
        else:
            st.session_state[error_key] = status.get("message") or "Unknown error."
            log_event("Fit run failed", f"{kind}: {status.get('message')}")

        st.rerun()

    _poll_job()


# ═══════════════════════════════════════════════════════════════════════════
# Point d'entrée
# ═══════════════════════════════════════════════════════════════════════════

def render() -> None:
    oim      = get_oim()
    registry = get_registry()

    if not st.session_state.MODEL:
        st.warning("⚠️ No model saved. Configure and save a model (Modelling tab).")
        return

    try:
        data = get_active_data(st.session_state.get('selected_files', []))
    except ValueError:
        # get_active_data() raises rather than returning None on an empty
        # selection — this used to be an unguarded call whose "if data is
        # None" check below could never actually run.
        st.warning("⚠️ No OIFITS data loaded. Go to the Data tab first.")
        return

    # ── Data — Model — Fit method ───────────────────────────────────────
    st.markdown("### A — Data · Model · Fit method")

    _render_dataset_summary()

    col1, col2 = st.columns(2)
    with col1:
        model_options = sorted(st.session_state.MODEL.keys())
        model_to_use_raw = st.selectbox(
            "Model to use", options=model_options,
            index=len(model_options) - 1, key="fit_model",
        )
    with col2:
        method_options = ["Random", "scipy χ² Minimization", "Grid search", "Emcee"]
        methode_raw = st.selectbox(
            "Method", method_options,
            index=method_options.index("Emcee"), key="fit_method",
        )

    try:
        # selectbox returns an unrecognized client value as-is — both
        # feed a dict/branch lookup right below (V4).
        model_to_use = choice(model_to_use_raw, model_options, "Model to use")
        methode      = choice(methode_raw, method_options, "Method")
    except InvalidInput as exc:
        st.error(str(exc))
        return

    _render_model_summary(model_to_use)

    st.markdown("---")

    if methode == "Random":
        _render_random(oim, registry, data, model_to_use)
    elif methode == "scipy χ² Minimization":
        _render_chi2(oim, registry, data, model_to_use)
    elif methode == "Grid search":
        _render_grid(oim, registry, data, model_to_use)
    else:
        _render_emcee(oim, registry, data, model_to_use)


# ═══════════════════════════════════════════════════════════════════════════
# Random search
# ═══════════════════════════════════════════════════════════════════════════

def _render_random(oim, registry, data, model_to_use: str) -> None:
    st.markdown("##### B — Random search configuration")
    ca1, ca2 = st.columns(2)
    with ca1:
        n_runs_raw   = st.number_input("Number of iterations", 10, 1000, 100, 10)
        use_seed     = st.checkbox("Fixed seed", value=True)
        seed_val_raw = st.number_input("Seed", 0, 99999, 42) if use_seed else None
    with ca2:
        rand_dtypes_raw = st.multiselect(
            "Data to use",
            FITTABLE_DATA_TYPES,
            default=["VIS2DATA", "T3PHI"],
        )

    try:
        # Widget bounds are cosmetic only — n_runs directly drives the
        # random_search() loop count (V4's "loop/step count" category).
        n_runs   = num(n_runs_raw, 10, 1000, "Number of iterations", integer=True)
        seed_val = num(seed_val_raw, 0, 99999, "Seed", integer=True) if use_seed else None
        rand_dtypes = choices(rand_dtypes_raw, FITTABLE_DATA_TYPES, "Data to use")
    except InvalidInput as exc:
        st.warning(str(exc))
        return

    model_comps = st.session_state.MODEL[model_to_use]["components"]
    if not model_comps:
        st.warning("The selected model is empty.")
        return

    def _build_params():
        return {
            'model_comps':  copy.deepcopy(model_comps),
            'file_paths':   resolve_selected_paths(st.session_state.get('selected_files', [])),
            'filter_specs': st.session_state.get('applied_filters', []),
            'n_runs':       n_runs,
            'seed':         seed_val,
        }

    def _on_done(handle, payload):
        # Rebuilt from the exact component dicts the job was submitted
        # with (handle['params']['model_comps']) rather than whatever
        # model_comps/model_to_use happens to be selected NOW — the model
        # editor is reachable while this job runs in the background, and a
        # user changing it mid-fit must not silently mismatch these
        # results against a different model.
        job_comps = handle['params']['model_comps']
        configs = [
            ComponentConfig(
                component_type=c['type'], registry=registry, name=c['name'],
                initial_values=c['initial_values'], param_ranges=c['param_ranges'],
                free_params=c['free_params'], interpolators=c.get('interpolators', {}),
                normalizations=c.get('normalizations', {}),
            )
            for c in job_comps
        ]
        bp, bc, hist = payload['best_params'], payload['best_chi2'], payload['history']
        best_comps = [cfg.create_instance(oim, bp.get(cfg.name, {})) for cfg in configs]
        apply_normalizations(oim, configs, best_comps)
        st.session_state.best_model_comps = [
            {'type': c['type'], 'name': c['name'],
             'initial_values': bp.get(c['name'], c['initial_values']),
             'param_ranges': c['param_ranges'],
             'free_params': c['free_params'],
             'interpolators': c.get('interpolators', {}),
             'normalizations': c.get('normalizations', {})}
            for c in job_comps
        ]
        st.session_state.optimization_done = True
        st.session_state.best_chi2         = bc
        st.session_state.history           = hist
        # Stocke l'objet modèle temporairement pour l'affichage
        st.session_state['_random_best_model'] = oim.oimModel(*best_comps)
        log_event("Fit run completed", f"Random best_chi2r={bc:.4f}")
        st.balloons()

    _run_fit_button(
        "🚀 Run random search", job_key="random_job", kind="random",
        build_params=_build_params, on_done=_on_done,
        start_detail=f"Random model={model_to_use} n_runs={n_runs} dtypes={','.join(rand_dtypes)}",
    )

    if not st.session_state.optimization_done:
        return

    st.markdown("### C — Random search results")
    st.success(f"Best χ²ᵣ: **{st.session_state.best_chi2:.4f}**")

    best_model = st.session_state.get('_random_best_model')
    if best_model:
        _, tbl = get_result_df(best_model, is_fit=False)
        st.dataframe(tbl, use_container_width=True)

        if st.button("💾 Save this best model", type="primary", use_container_width=True,
                     key="save_random"):
            update_model_from_fit(
                f"Best_Random_{model_to_use}", model_to_use,
                best_model, chi2r=st.session_state.best_chi2,
            )
            st.success(f"Model **Best_Random_{model_to_use}** saved!")
            log_event("Best model saved", f"Best_Random_{model_to_use}")

    # ── Graphiques d'historique ───────────────────────────────────────
    st.markdown("##### History")
    runs  = [r['run']   for r in st.session_state.history]
    chi2s = [r['chi2r'] for r in st.session_state.history]

    cummin, cur = [], float('inf')
    for v in chi2s:
        cur = min(cur, v)
        cummin.append(cur)

    gh1, gh2 = st.columns(2)
    with gh1:
        fig1, ax1 = plt.subplots(figsize=(7, 5))
        ax1.scatter(runs, chi2s, alpha=0.4, s=15, label='All runs')
        ax1.plot(runs, cummin, 'r-', lw=2, label='Best χ²ᵣ')
        ax1.set_xlabel('Run'); ax1.set_ylabel('χ²ᵣ')
        ax1.set_title('Evolution'); ax1.legend(); ax1.grid(alpha=.3)
        safe_pyplot(st, fig1)

    with gh2:
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        ax2.hist(chi2s, bins=30, alpha=.7, edgecolor='black')
        ax2.axvline(min(chi2s), color='r', ls='--', lw=2,
                    label=f'Min = {min(chi2s):.4f}')
        ax2.set_xlabel('χ²ᵣ'); ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution'); ax2.legend(); ax2.grid(alpha=.3)
        safe_pyplot(st, fig2)


# ═══════════════════════════════════════════════════════════════════════════
# scipy χ² Minimization
# ═══════════════════════════════════════════════════════════════════════════

def _render_chi2(oim, registry, data, model_to_use: str) -> None:
    st.markdown("### B — scipy χ² Minimization")
    opt_dtypes_raw = st.multiselect(
        "Data to fit", FITTABLE_DATA_TYPES,
        default=["VIS2DATA", "T3PHI"], key="chi2_dtypes",
    )
    try:
        opt_dtypes = choices(opt_dtypes_raw, FITTABLE_DATA_TYPES, "Data to fit")
    except InvalidInput as exc:
        st.warning(str(exc))
        return

    model_chi2 = build_oim_model(oim, registry,
                                 st.session_state.MODEL[model_to_use]["components"])
    if model_chi2 is None:
        st.error("Cannot build model.")
        return

    def _build_params():
        return {
            'model_comps':  copy.deepcopy(st.session_state.MODEL[model_to_use]["components"]),
            'file_paths':   resolve_selected_paths(st.session_state.get('selected_files', [])),
            'filter_specs': st.session_state.get('applied_filters', []),
            'dtypes':       opt_dtypes,
            'model_to_use': model_to_use,
        }

    def _on_done(handle, payload):
        params = handle['params']
        # "Before" model/chi2r is recomputed here (not carried over from
        # pre-submission) so it's guaranteed to match the exact data/model
        # the job actually ran against — see core/fit_worker.py's
        # compute_initial() docstring.
        model_init, chi2_init = fit_worker.compute_initial(oim, registry, params)
        lmfit = fit_worker.reconstruct_chi2(oim, registry, params, payload)
        st.session_state.chi2_result = {
            'model_initial':   model_init,
            'best_chi2_model': lmfit.simulator.model,
            'chi2_init':       chi2_init,
            'chi2_final':      lmfit.simulator.chi2r,
            'lmfit':           lmfit,
            'model_to_use':    params['model_to_use'],
            'dtypes':          params['dtypes'],
        }
        log_event(
            "Fit run completed",
            f"chi2 chi2r={chi2_init:.4f}->{lmfit.simulator.chi2r:.4f}",
        )
        st.balloons()

    _run_fit_button(
        "▶️ Run", job_key="chi2_job", kind="chi2",
        build_params=_build_params, on_done=_on_done,
        start_detail=f"chi2 model={model_to_use} dtypes={','.join(opt_dtypes)}",
    )

    # ── Code reproductible — right after Run, visible without a click,
    # so it can be copied whether or not the fit has been run yet ───────
    with st.expander("Reproducible Python code", expanded=False):
        st.code(
            generate_fitting_code(
                method="chi2",
                result={"dtypes": opt_dtypes},
                data_filenames=st.session_state.get("selected_files", []),
                model_comps=st.session_state.MODEL[model_to_use]["components"],
                applied_filters=st.session_state.get("applied_filters", []),
                registry=registry,
            ),
            language="python",
        )

    if st.session_state.chi2_result is None:
        return

    r = st.session_state.chi2_result

    st.markdown("### C — Results")
    if r['chi2_final'] > r['chi2_init']:
        st.warning(f"⚠️ Divergence: {r['chi2_init']:.2f} → {r['chi2_final']:.2f}")
    else:
        st.success(f"✅ χ²ᵣ: {r['chi2_init']:.2f} → {r['chi2_final']:.2f}")

    # ── Tableaux avant/après ──────────────────────────────────────────
    cr1, cr2 = st.columns(2)
    with cr1:
        st.markdown(f"**Before** (χ²ᵣ = {r['chi2_init']:.2f})")
        _, tbl1 = get_result_df(r['model_initial'], is_fit=False)
        st.dataframe(tbl1, use_container_width=True)
    with cr2:
        st.markdown(f"**After** (χ²ᵣ = {r['chi2_final']:.2f})")
        _, tbl2 = get_result_df(r['best_chi2_model'], is_fit=False)
        st.dataframe(tbl2, use_container_width=True)

    # ── Figure 4 panneaux ─────────────────────────────────────────────
    with st.expander("Model image parameters", expanded=False):
        cc1, cc2 = st.columns(2)
        with cc1:
            chi2_clip_lo = st.number_input("Model image colormap percentile min", 0., 100., 0.,
                                           key="chi2_img_clip_lo")
        with cc2:
            chi2_clip_hi = st.number_input("Model image colormap percentile max", 0., 100., 100.,
                                           key="chi2_img_clip_hi")
    # Widget bounds aren't server-enforced — re-validate before use.
    chi2_clip_lo, chi2_clip_hi = sorted((
        min(max(float(chi2_clip_lo), 0.), 100.),
        min(max(float(chi2_clip_hi), 0.), 100.),
    ))

    try:
        data.useFilter = True
        # decompose_model_flux()/extract_model_image() each build and
        # compute() one oimSimulator per model component — the dominant
        # cost on this tab, otherwise redone on every Streamlit rerun
        # triggered *anywhere* in the app for as long as this result stays
        # displayed (app.py's st.tabs() runs every page's render() every
        # rerun, not just the visible one). r['best_chi2_model'] is set
        # once when the fit completes and never reassigned afterwards, so
        # its id() is a safe, cheap signature; the active dataset/filters
        # are included too since decompose_model_flux() depends on `data`.
        decomp_sig = (
            id(r['best_chi2_model']),
            tuple(sorted(st.session_state.get('selected_files', []))),
            repr(st.session_state.get('applied_filters', [])),
        )
        decomp = memoize(
            "chi2_flux_decomp", decomp_sig,
            lambda: decompose_model_flux(oim, r['best_chi2_model'], data),
        )

        # One panel per data type actually used for this fit (r['dtypes'])
        # — previously hardcoded to VIS2DATA + T3PHI regardless of what
        # "Data to fit" was actually set to, so e.g. a VISAMP-only fit
        # still only ever showed VIS²/T3PHI (neither part of the fit).
        dtype_axes_src = [
            (dtype, r['lmfit'].simulator.plotWithResiduals(
                [dtype], xunit="cycle/mas", kwargsData=dict(color="byBaseline"))[1][0])
            for dtype in r['dtypes']
        ]
        d_img = memoize(
            "chi2_model_image", id(r['best_chi2_model']),
            lambda: extract_model_image(oim, r['best_chi2_model']),
        )
        fig_flux = plot_flux_decomposition(decomp, data)
        ax_flux_src = fig_flux.axes[0]
        plt.close('all')

        n_panels = 2 + len(dtype_axes_src)  # FLUXDATA + one per dtype + model image
        fig_cmp, axes_cmp = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))

        copy_axes_lines(ax_flux_src, axes_cmp[0])
        axes_cmp[0].set_title("FLUXDATA / components")
        handles, labels = axes_cmp[0].get_legend_handles_labels()
        seen = {}
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h
        axes_cmp[0].legend(seen.values(), seen.keys(), fontsize=7)

        for i, (dtype, ax_src) in enumerate(dtype_axes_src, start=1):
            copy_axes_lines(ax_src, axes_cmp[i])
            axes_cmp[i].set_title(dtype)

        # Astronomical convention: RA increases to the left (East left).
        d_extent_half = d_img.shape[-1] * 0.05 / 2  # matches extract_model_image() default img_scale
        d_img_disp = d_img[0, 0] ** 1.0
        d_vmin, d_vmax = np.percentile(d_img_disp, [chi2_clip_lo, chi2_clip_hi])
        axes_cmp[-1].imshow(
            d_img_disp, cmap='hot', origin='lower',
            extent=[d_extent_half, -d_extent_half, -d_extent_half, d_extent_half],
            vmin=d_vmin, vmax=d_vmax,
        )
        axes_cmp[-1].set_xlabel("ΔRA (mas)")
        axes_cmp[-1].set_ylabel("ΔDec (mas)")
        axes_cmp[-1].set_title("Model")

        plt.tight_layout()
        safe_pyplot(st, fig_cmp, use_container_width=True)
        plt.close(fig_flux)

    except Exception as exc:
        st.warning(f"Cannot display comparison: {exc}")

    if st.button("💾 Save best χ² model", use_container_width=True,
                 key="save_chi2", type="primary"):
        update_model_from_fit(
            f"Best_Chi2r_{r['model_to_use']}", r['model_to_use'],
            r['best_chi2_model'], chi2r=r['chi2_final'],
        )
        st.success(f"Model **Best_Chi2r_{r['model_to_use']}** saved!")
        log_event("Best model saved", f"Best_Chi2r_{r['model_to_use']}")


# ═══════════════════════════════════════════════════════════════════════════
# Grid search — regular grid χ² exploration
# https://oimodeler.readthedocs.io/en/latest/fitter.html#regular-grid-exploration
# ═══════════════════════════════════════════════════════════════════════════

def _render_grid(oim, registry, data, model_to_use: str) -> None:
    st.markdown("### B — Grid search (χ² exploration)")

    grid_dtypes_raw = st.multiselect(
        "Data to fit", FITTABLE_DATA_TYPES,
        default=["VIS2DATA", "T3PHI"], key="grid_dtypes",
    )
    try:
        grid_dtypes = choices(grid_dtypes_raw, FITTABLE_DATA_TYPES, "Data to fit")
    except InvalidInput as exc:
        st.warning(str(exc))
        return

    model_comps = st.session_state.MODEL[model_to_use]["components"]
    if not model_comps:
        st.warning("The selected model is empty.")
        return

    model_grid = build_oim_model(oim, registry, model_comps)
    if model_grid is None:
        st.error("Cannot build model.")
        return

    free_params = model_grid.getFreeParameters()
    if not free_params:
        st.warning("The current model has no free parameters to explore.")
        return
    free_names = sorted(free_params.keys())

    ndim_options = [1, 2] if len(free_names) >= 2 else [1]
    ndim_raw = st.radio(
        "Grid dimensions", ndim_options, horizontal=True, key="grid_ndim",
        help="oimodeler's regular grid explorer supports any dimensionality; "
             "this app limits it to 1D/2D to keep a single grid search bounded.",
    )
    try:
        ndim = choice(ndim_raw, tuple(ndim_options), "Grid dimensions")
    except InvalidInput as exc:
        st.warning(str(exc))
        return
    if ndim == 2 and len(free_names) < 2:
        st.warning(
            "The current model has only one free parameter — a 2D grid "
            "needs at least two."
        )
        return

    axis_raw = []
    gcols = st.columns(ndim)
    for i in range(ndim):
        with gcols[i]:
            st.markdown(f"**Axis {i + 1}**")
            # Default each axis to a distinct free parameter (axis 2 to the
            # 2nd one, etc.) — st.selectbox otherwise defaults every axis to
            # index 0, so two axes would start on the same parameter and
            # immediately fail the "must use different parameters" check
            # below with no obvious way to notice why the button is gone.
            name_raw = st.selectbox(
                "Parameter", free_names, key=f"grid_param_{i}",
                index=min(i, len(free_names) - 1),
            )
            p = free_params.get(name_raw)
            lo_default = float(p.min) if p is not None and p.min is not None else 0.0
            hi_default = float(p.max) if p is not None and p.max is not None else 1.0
            lo_raw = st.number_input("Min", value=lo_default, key=f"grid_lo_{i}")
            hi_raw = st.number_input("Max", value=hi_default, key=f"grid_hi_{i}")
            n_raw  = st.number_input(
                "Grid points", 2, MAX_GRID_AXIS_POINTS, 20, key=f"grid_n_{i}",
            )
            axis_raw.append({'name_raw': name_raw, 'lo_raw': lo_raw,
                             'hi_raw': hi_raw, 'n_raw': n_raw})

    try:
        # Widget bounds are cosmetic only — re-validate before use (V4).
        # A grid point costs one simulator.compute() call, so the *total*
        # (product across axes) is what's actually bounded, not just each
        # axis independently (V6/V7's DoS-by-large-computation category).
        axes = []
        total_points = 1
        for i, a in enumerate(axis_raw):
            name = choice(a['name_raw'], free_names, f"Axis {i + 1} parameter")
            lo   = num(a['lo_raw'], -1e12, 1e12, f"Axis {i + 1} min")
            hi   = num(a['hi_raw'], -1e12, 1e12, f"Axis {i + 1} max")
            if lo >= hi:
                raise InvalidInput(f"Axis {i + 1}: min must be smaller than max.")
            n = num(a['n_raw'], 2, MAX_GRID_AXIS_POINTS, f"Axis {i + 1} grid points",
                    integer=True)
            total_points *= n
            axes.append({'name': name, 'lo': lo, 'hi': hi, 'n': n})

        if len({a['name'] for a in axes}) != len(axes):
            raise InvalidInput("Grid axes must use different parameters.")
        if total_points > MAX_GRID_POINTS:
            raise InvalidInput(
                f"Grid too large: {total_points} points requested "
                f"(max {MAX_GRID_POINTS}). Reduce the grid points per axis."
            )
    except InvalidInput as exc:
        st.warning(str(exc))
        return

    st.caption(
        f"Grid size: {total_points} point"
        f"{'s' if total_points != 1 else ''} "
        f"({' × '.join(str(a['n']) for a in axes)})"
    )

    def _build_params():
        return {
            'model_comps':  copy.deepcopy(st.session_state.MODEL[model_to_use]["components"]),
            'file_paths':   resolve_selected_paths(st.session_state.get('selected_files', [])),
            'filter_specs': st.session_state.get('applied_filters', []),
            'dtypes':       grid_dtypes,
            'axes':         axes,
            'model_to_use': model_to_use,
        }

    def _on_done(handle, payload):
        params = handle['params']
        model_init, chi2_init = fit_worker.compute_initial(oim, registry, params)
        gfit = fit_worker.reconstruct_grid(oim, registry, params, payload)
        st.session_state.grid_result = {
            'model_initial':   model_init,
            'best_grid_model': gfit.simulator.model,
            'chi2_init':       chi2_init,
            'chi2_final':      gfit.simulator.chi2r,
            'gfit':            gfit,
            'model_to_use':    params['model_to_use'],
            'dtypes':          params['dtypes'],
            'axes':            params['axes'],
        }
        log_event(
            "Fit run completed",
            f"grid chi2r={chi2_init:.4f}->{gfit.simulator.chi2r:.4f}",
        )
        st.balloons()

    _run_fit_button(
        "🧮 Run grid search", job_key="grid_job", kind="grid",
        build_params=_build_params, on_done=_on_done,
        start_detail=(
            f"grid model={model_to_use} dtypes={','.join(grid_dtypes)} "
            f"axes={[a['name'] for a in axes]} size={total_points}"
        ),
    )

    # ── Code reproductible — right after Run, visible without a click ───
    with st.expander("Reproducible Python code", expanded=False):
        st.code(
            generate_fitting_code(
                method="grid",
                result={"dtypes": grid_dtypes, "axes": axes},
                data_filenames=st.session_state.get("selected_files", []),
                model_comps=st.session_state.MODEL[model_to_use]["components"],
                applied_filters=st.session_state.get("applied_filters", []),
                registry=registry,
            ),
            language="python",
        )

    if st.session_state.grid_result is None:
        return

    r = st.session_state.grid_result

    st.markdown("### C — Results")
    if r['chi2_final'] > r['chi2_init']:
        st.warning(f"⚠️ Divergence: {r['chi2_init']:.2f} → {r['chi2_final']:.2f}")
    else:
        st.success(f"✅ χ²ᵣ: {r['chi2_init']:.2f} → {r['chi2_final']:.2f}")

    # ── Best grid point (table)  |  χ² map — same row ───────────────────
    col_tbl, col_map = st.columns(2)
    with col_tbl:
        st.markdown("##### Best grid point")
        _, tbl_grid = get_result_df(r['best_grid_model'], is_fit=False)
        st.dataframe(tbl_grid, use_container_width=True)

    fig_map = None
    with col_map:
        st.markdown("##### χ² map")
        is_2d      = len(r['axes']) == 2
        scale_opts = ["log", "linear"]
        with st.expander("Plot parameters", expanded=False):
            yscale_raw = st.selectbox(
                "χ² scale", scale_opts, key="grid_map_scale",
                help="Log scale (default) makes the minimum easier to spot "
                     "when a few points dominate the range.",
            )
        try:
            yscale = choice(yscale_raw, scale_opts, "χ² scale")
        except InvalidInput as exc:
            st.warning(str(exc))
            yscale = "log"
        try:
            try:
                plot_kwargs = {"norm": LogNorm()} if (is_2d and yscale == "log") else {}
                fig_map, _ax_map = r['gfit'].plotMap(
                    plotContour=is_2d, plotMinLines=True, **plot_kwargs,
                )
                if not is_2d and yscale == "log":
                    _ax_map.set_yscale("log")
            except ValueError:
                # LogNorm needs strictly positive data — falls back to
                # linear if any grid point's chi2r is exactly 0 (a
                # perfect fit) instead of losing the whole map.
                fig_map, _ax_map = r['gfit'].plotMap(
                    plotContour=is_2d, plotMinLines=True,
                )
            safe_pyplot(st, fig_map, use_container_width=True)
        except Exception:
            logger.exception("Grid map rendering failed")
            st.warning("Could not render the χ² map for this grid.")

    grid_csv = _grid_map_to_csv(r['gfit'], r['axes'])

    # ── Code reproductible (built before the buttons below, so the zip
    # download can reuse it without recomputation) ─────────────────────
    code = generate_fitting_code(
        method="grid",
        result={"dtypes": r['dtypes'], "axes": r['axes']},
        data_filenames=st.session_state.get("selected_files", []),
        model_comps=st.session_state.MODEL[r["model_to_use"]]["components"],
        applied_filters=st.session_state.get("applied_filters", []),
        registry=registry,
    )
    safe_model_name = re.sub(r'[^A-Za-z0-9_.-]', '_', str(r['model_to_use']))[:100] or "model"

    # ── Save / Download — same row, below table + map ───────────────────
    col_save, col_dl = st.columns(2)
    with col_save:
        if st.button("💾 Save best grid model", type="primary", use_container_width=True, key="save_grid"):
            update_model_from_fit(
                f"Best_Grid_{r['model_to_use']}", r['model_to_use'],
                r['best_grid_model'], chi2r=r['chi2_final'],
            )
            st.success(f"Model **Best_Grid_{r['model_to_use']}** saved!")
            log_event("Best model saved", f"Best_Grid_{r['model_to_use']}")
    with col_dl:
        _render_zip_download(
            zip_key=f"grid_zip_{id(r)}",
            build_fn=lambda: build_results_zip(
                param_table=tbl_grid,
                code=code,
                figures={"chi2_map": fig_map},
                extra_files={
                    "grid_chi2map.csv": grid_csv,
                    "activity_log.txt": get_log_text(),
                    **_all_models_as_txt(registry),
                },
            ),
            file_name=f"grid_results_{safe_model_name}.zip",
            log_detail=f"grid model={r['model_to_use']}",
        )


# ═══════════════════════════════════════════════════════════════════════════
# Emcee
# ═══════════════════════════════════════════════════════════════════════════

def _build_computed_simulator(oim, data, model):
    """oim.oimSimulator(data=data, model=model) with its simulated data
    already computed — a plain function (not a lambda) so it can wrap the
    two-statement sequence for components.memo.memoize()'s compute arg."""
    sim = oim.oimSimulator(data=data, model=model)
    sim.compute(computeChi2=False, computeSimulatedData=True)
    return sim


def _render_emcee(oim, registry, data, model_to_use: str) -> None:
    st.markdown("### B — Emcee MCMC")

    model_emcee = build_oim_model(
        oim, registry,
        st.session_state.MODEL[model_to_use]["components"],
    )
    if model_emcee is None:
        st.error("Cannot build model.")
        return

    # Rule of thumb defaults, from the current model's free-parameter count:
    # 2*nfree+1 walkers, up to 500 steps per free parameter — both clamped
    # to the server-enforced caps below, never exceeding them. Floored at
    # 4 walkers regardless of nfree: oimFitterEmcee's default moves
    # (DEMove + DESnookerMove, see oimFitterEmcee._prepare) split the
    # ensemble into two halves each needing at least 2 walkers to draw a
    # proposal pair from — reproduced directly against oimodeler with
    # nwalkers=3 (2*1+1 for a 1-free-parameter model): "ValueError: a must
    # be greater than 0 unless no samples are taken" the instant sampling
    # starts, regardless of steps/data. 4 was confirmed to work for the
    # same model.
    nb_free         = len(model_emcee.getFreeParameters())
    default_walkers = min(max(2 * nb_free + 1, 4), MAX_EMCEE_WALKERS)
    default_steps   = min(max(500 * nb_free, 0), MAX_EMCEE_STEPS)

    # Emcee's "gaussian" init mode requires every free parameter to
    # already have a well-defined range around a sensible starting value —
    # "random" (uniform over each parameter's bounds) is the only mode
    # that works unconditionally, so it's the only one offered here.
    init_mode = "random"
    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        emcee_dtypes_raw = st.multiselect(
            "Data to fit", FITTABLE_DATA_TYPES,
            default=["VIS2DATA", "T3PHI"], key="emcee_dtypes",
        )
    with ec2:
        nb_walkers_raw = st.number_input(
            "Walkers", 4, MAX_EMCEE_WALKERS, default_walkers, key="emcee_walkers",
            help=f"Default: 2×(free parameters)+1 = {default_walkers} for this model. "
                 "Minimum 4: oimodeler's default Emcee moves need the walker "
                 "ensemble to split into two halves of at least 2 each.",
        )
    with ec3:
        nb_steps_raw = st.number_input(
            "Steps", 0, MAX_EMCEE_STEPS, default_steps, key="emcee_steps",
            help=f"Default: min(500×(free parameters), {MAX_EMCEE_STEPS}) = {default_steps} for this model.",
        )

    try:
        # Widget bounds are cosmetic only. nb_walkers/nb_steps directly
        # size the MCMC run — the concrete CPU DoS vector from the audit
        # (V7's mitigation is a separate semaphore/cooldown workstream,
        # but the values themselves must still be bounded server-side, V4).
        emcee_dtypes = choices(emcee_dtypes_raw, FITTABLE_DATA_TYPES, "Data to fit")
        nb_walkers   = num(nb_walkers_raw, 4, MAX_EMCEE_WALKERS, "Walkers", integer=True)
        nb_steps     = num(nb_steps_raw, 0, MAX_EMCEE_STEPS, "Steps", integer=True)
    except InvalidInput as exc:
        st.warning(str(exc))
        return

    def _build_params():
        # Per-session, per-job unique path (services/storage.py's
        # session_dir()) — a single shared "/tmp/sampler_emcee.txt" used by
        # every session on the server caused two race conditions under
        # concurrent fits: one session's pre-run unlink() deleting the
        # inode another session's HDFBackend had open ("No such file or
        # directory"), and two sessions' HDFBackend opening the same path
        # at once ("file is already open for read-only"). Left in place
        # after the run (not unlinked) since "Refine results" below
        # re-reads it via emfit.getResults() later in the session;
        # session_dir()'s own TTL-based purge_expired() reclaims it
        # eventually.
        sampler_path = session_dir() / f"sampler_{uuid.uuid4().hex}.txt"
        return {
            'model_comps':  copy.deepcopy(st.session_state.MODEL[model_to_use]["components"]),
            'file_paths':   resolve_selected_paths(st.session_state.get('selected_files', [])),
            'filter_specs': st.session_state.get('applied_filters', []),
            'dtypes':       emcee_dtypes,
            'nwalkers':     nb_walkers,
            'nsteps':       nb_steps,
            'init':         init_mode,
            'sampler_path': str(sampler_path),
            'model_to_use': model_to_use,
        }

    def _on_done(handle, payload):
        params = handle['params']
        model_init, chi2_init = fit_worker.compute_initial(oim, registry, params)
        emfit = fit_worker.reconstruct_emcee(oim, registry, params, payload)
        st.session_state.emcee_result = {
            'model_initial':    model_init,
            'best_emcee_model': emfit.simulator.model,
            'chi2_init':        chi2_init,
            'chi2_final':       emfit.simulator.chi2r,
            'lmfit':            emfit,
            'model_to_use':     params['model_to_use'],
            'dtypes':           params['dtypes'],
            'nwalkers':         params['nwalkers'],
            'nsteps':           params['nsteps'],
            'init':             params['init'],
        }
        log_event(
            "Fit run completed",
            f"emcee chi2r={chi2_init:.4f}->{emfit.simulator.chi2r:.4f}",
        )
        st.balloons()

    _run_fit_button(
        "▶️ Run Emcee", job_key="emcee_job", kind="emcee",
        build_params=_build_params, on_done=_on_done,
        start_detail=(
            f"emcee model={model_to_use} dtypes={','.join(emcee_dtypes)} "
            f"walkers={nb_walkers} steps={nb_steps} init={init_mode}"
        ),
    )

    # ── Code reproductible — right after Run, visible without a click ───
    with st.expander("Reproducible Python code", expanded=False):
        st.code(
            generate_fitting_code(
                method="emcee",
                result={
                    "dtypes":   emcee_dtypes,
                    "nwalkers": nb_walkers,
                    "nsteps":   nb_steps,
                    "init":     init_mode,
                },
                data_filenames=st.session_state.get("selected_files", []),
                model_comps=st.session_state.MODEL[model_to_use]["components"],
                applied_filters=st.session_state.get("applied_filters", []),
                registry=registry,
            ),
            language="python",
        )

    if st.session_state.emcee_result is None:
        return

# ── Tab Code & Save ───────────────────────────────────────────────────

    er = st.session_state.emcee_result

    st.markdown("### C — Results")

    with st.expander("🔧 Refine results (discard burn-in / χ² threshold)", expanded=False):
        show_pending_flash("emcee_refine_flash")
        st.caption(
            "Re-processes the existing MCMC chain — no new sampling. Matches "
            "oimodeler's own getResults()/printResults()/walkersPlot()/"
            "cornerPlot() `mode`/`discard`/`thin`/`chi2limfact` arguments. "
            "Applying refreshes the fitted parameters, model image, Data vs "
            "model and FLUXDATA tabs below, as well as the Walkers and Corner plots."
        )
        max_discard = max(er['nsteps'] - 1, 0)
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            mode_options = ["best", "mean", "median"]
            mode_raw = st.selectbox(
                "Mode", mode_options,
                index=mode_options.index(er.get('mode', 'best')),
                key="em_refine_mode",
            )
        with rc2:
            discard_raw = st.number_input(
                "Discard (burn-in steps)", 0, max_discard,
                min(er.get('discard', 0), max_discard), key="em_refine_discard",
            )
        with rc3:
            thin_raw = st.number_input(
                "Thin", 1, max(er['nsteps'], 1), er.get('thin', 1), key="em_refine_thin",
            )
        with rc4:
            chi2limfact_raw = st.number_input(
                "χ² lim factor", 0.01, 1000.0, er.get('chi2limfact', 20.0),
                key="em_refine_chi2limfact",
            )

        if st.button("🔄 Apply", type="primary", use_container_width=True, key="btn_refine_emcee"):
            try:
                mode        = choice(mode_raw, mode_options, "Mode")
                discard     = num(discard_raw, 0, max_discard, "Discard", integer=True)
                thin        = num(thin_raw, 1, max(er['nsteps'], 1), "Thin", integer=True)
                chi2limfact = num(chi2limfact_raw, 0.01, 1000.0, "χ² lim factor")
            except InvalidInput as exc:
                st.warning(str(exc))
            else:
                try:
                    er['lmfit'].getResults(mode=mode, discard=discard, thin=thin,
                                           chi2limfact=chi2limfact)
                    er['best_emcee_model'] = er['lmfit'].simulator.model
                    er['chi2_final']       = er['lmfit'].simulator.chi2r
                    er['mode'], er['discard'], er['thin'], er['chi2limfact'] = (
                        mode, discard, thin, chi2limfact,
                    )
                    log_event(
                        "Emcee results refined",
                        f"mode={mode} discard={discard} thin={thin} chi2limfact={chi2limfact}",
                    )
                    queue_flash("emcee_refine_flash", "✅ Results refreshed.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not refine results: {exc}")

    st.markdown(f"χ²ᵣ: **{er['chi2_init']:.2f}** → **{er['chi2_final']:.2f}**")
    if er.get('discard') or er.get('thin', 1) != 1 or er.get('chi2limfact', 20) != 20 or er.get('mode', 'best') != 'best':
        st.caption(
            f"Refined with mode={er.get('mode', 'best')}, discard={er.get('discard', 0)}, "
            f"thin={er.get('thin', 1)}, χ² lim factor={er.get('chi2limfact', 20)}"
        )
    st.markdown("##### Fitted parameters")
    _, tbl_em = get_result_df(er['best_emcee_model'], is_fit=False)
    st.dataframe(tbl_em, use_container_width=True, height=350)

    if st.button("💾 Save best Emcee model", type="primary", use_container_width=True,
                 key="save_emcee"):
        update_model_from_fit(
            f"Best_Emcee_{er['model_to_use']}", er['model_to_use'],
            er['best_emcee_model'], chi2r=er['chi2_final'],
        )
        st.success(f"Model **Best_Emcee_{er['model_to_use']}** saved!")
        log_event("Best model saved", f"Best_Emcee_{er['model_to_use']}")

    # Full reproducible code (including any refine mode/discard/thin/
    # chi2limfact) — no longer shown here as its own expander (moved to
    # right after the Run button above); kept as a variable since the
    # results zip download below still bundles it.
    code = generate_fitting_code(
        method="emcee",
        result={
            "dtypes":      er['dtypes'],
            "nwalkers":    er['nwalkers'],
            "nsteps":      er['nsteps'],
            "init":        er['init'],
            "mode":        er.get('mode', 'best'),
            "discard":     er.get('discard', 0),
            "thin":        er.get('thin', 1),
            "chi2limfact": er.get('chi2limfact', 20),
        },
        data_filenames=st.session_state.get("selected_files", []),
        model_comps=st.session_state.MODEL[er["model_to_use"]]["components"],
        applied_filters=st.session_state.get("applied_filters", []),
        registry=registry,
    )


# ── Résultats ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Results display")

    # Populated by the tabs below, if their figure was generated successfully.
    # Reused as-is by the "Download results" zip further down — nothing is
    # regenerated.
    fig_0 = fig_img = fw = fc = None

    # Data type(s) actually used for this fit (er['dtypes']) — previously
    # this tab always plotted VIS2DATA + T3PHI regardless of what "Data to
    # fit" was set to, so e.g. a VISAMP-only fit still only ever showed
    # VIS²/T3PHI, neither of which was part of the fit.
    plot_dtypes = er.get('dtypes') or ['VIS2DATA', 'T3PHI']
    st.markdown(plot_dtypes)
    if 'FLUXDATA' in plot_dtypes : 
        plot_dtypes.remove('FLUXDATA')
    st.markdown(plot_dtypes)
    
    tabs = st.tabs(["Data vs model", "Model image", "FLUXDATA / components", "Walkers", "Corner plot"])
    tab_vis, tab_img, tab_flux, tab_walk, tab_corner = tabs

    # ── Data vs model ────────────────────────────────────────────────
    with tab_vis:
        st.caption(f"Data type(s) used for this fit: {', '.join(plot_dtypes)}.")
        col_p, col_g = st.columns([1, 2])
        with col_p:
            with st.expander("Axis controls", expanded=False):
                st.write("$X$ axis")
                vt_xs  = st.selectbox("X scale", ["linear", "log"], key="em_vt_xs")
                vt_xmn = st.number_input("Xmin (cycle/mas)", value=0., key="em_vt_xmn")
                vt_xmx = st.number_input("Xmax (cycle/mas)", value=5., key="em_vt_xmx")

                panel_settings = []
                for dtype in plot_dtypes:
                    st.write(f"**{dtype}**")
                    default_range = _DEFAULT_Y_RANGE.get(dtype)
                    auto = st.checkbox(
                        "Auto Y range", value=default_range is None, key=f"em_vt_{dtype}_auto",
                    )
                    yscale = st.selectbox(
                        "Y scale", ["linear", "log"], key=f"em_vt_{dtype}_yscale",
                    )
                    ymin = ymax = None
                    if not auto:
                        lo_default, hi_default = default_range or (0.0, 1.0)
                        ymin = st.number_input("Ymin", value=lo_default, key=f"em_vt_{dtype}_ymin")
                        ymax = st.number_input("Ymax", value=hi_default, key=f"em_vt_{dtype}_ymax")
                    panel_settings.append((dtype, yscale, ymin, ymax))
        with col_g:
            try:
                # oimSimulator(...).compute() over the full dataset is the
                # dominant cost on this tab — memoized for the same reason
                # as the chi2 flux-decomposition above (see its comment).
                # er['best_emcee_model'] is set once on fit completion and
                # never reassigned afterwards, so id() is a safe signature;
                # axis-control widgets are deliberately excluded since they
                # only affect the cheap set_xlim/set_ylim calls below, not
                # sim_plot.plot() itself.
                sim_sig = (
                    id(er['best_emcee_model']),
                    tuple(sorted(st.session_state.get('selected_files', []))),
                    repr(st.session_state.get('applied_filters', [])),
                    tuple(plot_dtypes),
                )
                sim_plot = memoize(
                    "emcee_data_vs_model_sim", sim_sig,
                    lambda: _build_computed_simulator(oim, data, er['best_emcee_model']),
                )
                fig_0, ax_0 = sim_plot.plot(plot_dtypes)

                for i, (dtype, yscale, ymin, ymax) in enumerate(panel_settings):
                    ax_0[i].set_xscale(vt_xs); ax_0[i].set_yscale(yscale)
                    ax_0[i].set_xlim(vt_xmn * 1e7, vt_xmx * 1e7)
                    if ymin is not None and ymax is not None and ymin < ymax:
                        ax_0[i].set_ylim(ymin, ymax)
                    ax_0[i].set_title(dtype); ax_0[i].grid(True, alpha=0.3)

                safe_pyplot(st, fig_0, use_container_width=True)
            except Exception as exc:
                st.warning(f"{', '.join(plot_dtypes)}: {exc}")

    # ── MODEL IMAGE ───────────────────────────────────────────────────
    with tab_img:
        img_cmap_options = ["hot", "inferno", "viridis", "plasma", "gray", "afmhot"]
        col_p, col_g = st.columns([1, 2])
        with col_p:
            with st.expander("Image parameters", expanded=False):
                img_gamma_raw = st.slider("Gamma γ", 0.05, 1.0, 1.0, 0.05, key="em_img_gamma")
                img_cmap_raw  = st.selectbox(
                    "Colormap", img_cmap_options,
                    key="em_img_cmap",
                )
                img_size_raw  = st.number_input("Image size (px)", 64, 512, 128,
                                            step=64, key="em_img_size")
                img_scale_raw = st.number_input("Scale (mas/px)", 0.1, 10., 1.,
                                            step=0.1, key="em_img_scale")
                use_wl    = st.checkbox("Filter on λ", value=False, key="em_img_use_wl")
                wl_val_raw = 3.5
                if use_wl:
                    wl_val_raw = st.number_input("λ (µm)", value=3.5, step=0.1,
                                             key="em_img_wl")
                img_clip_lo = st.number_input("Colormap percentile min", 0., 100., 0.,
                                              key="em_img_clip_lo")
                img_clip_hi = st.number_input("Colormap percentile max", 0., 100., 100.,
                                              key="em_img_clip_hi")
        with col_g:
            try:
                # Widget bounds are cosmetic only — img_size/img_scale feed
                # extract_model_image()'s array allocation directly, the
                # concrete OOM DoS vector from the audit (V6).
                img_gamma = num(img_gamma_raw, 0.05, 1.0, "Gamma")
                img_cmap  = choice(img_cmap_raw, img_cmap_options, "Colormap")
                img_size  = num(img_size_raw, 64, 512, "Image size", integer=True)
                img_scale = num(img_scale_raw, 0.1, 10.0, "Scale")
                wl_val = num(wl_val_raw, 0.1, 30.0, "Wavelength") * 1e-6

                # extract_model_image()'s FFT synthesis is the dominant
                # cost here — memoized, keyed on exactly what feeds the
                # array itself (img_size/img_scale/wl_val); gamma/cmap/
                # clip only affect the cheap display step below.
                img_data = memoize(
                    "emcee_model_image",
                    (id(er['best_emcee_model']), img_size, img_scale, wl_val),
                    lambda: extract_model_image(
                        oim, er['best_emcee_model'],
                        img_size=img_size, img_scale=img_scale, wl_value=wl_val,
                    ),
                )
                display_img = img_data[0, 0] ** img_gamma
                extent_half = img_size * img_scale / 2

                # Widget bounds aren't server-enforced — re-validate before use.
                clip_lo, clip_hi = sorted((
                    min(max(float(img_clip_lo), 0.), 100.),
                    min(max(float(img_clip_hi), 0.), 100.),
                ))
                vmin, vmax = np.percentile(display_img, [clip_lo, clip_hi])

                fig_img, ax_img = plt.subplots(figsize=(5, 5))
                # Astronomical convention: RA increases to the left (East left).
                im_plot = ax_img.imshow(
                    display_img, cmap=img_cmap, origin='lower',
                    extent=[extent_half, -extent_half, -extent_half, extent_half],
                    vmin=vmin, vmax=vmax,
                )
                # fig_img.colorbar (not plt.colorbar): see the same fix's
                # comment in pages/explorer.py — plt.colorbar() attaches to
                # pyplot's global "current figure", which drifts once
                # several tabs/figures are built in the same rerun.
                fig_img.colorbar(im_plot, ax=ax_img, label=f'Intensity (γ={img_gamma})')
                ax_img.set_xlabel("ΔRA (mas)"); ax_img.set_ylabel("ΔDec (mas)")
                wl_label = f" @ {wl_val*1e6:.2f} µm" if wl_val else ""
                ax_img.set_title(f"Model{wl_label}")
                safe_pyplot(st, fig_img, use_container_width=True)
            except InvalidInput as exc:
                st.warning(str(exc))
            except Exception:
                logger.exception("Model image rendering failed")
                st.warning("Could not render the model image for the current settings.")

    # ── FLUXDATA / components ─────────────────────────────────────────
    with tab_flux:
        st.caption("No adjustable parameters.")
        try:
            data.useFilter = True
            decomp_em_sig = (
                id(er['best_emcee_model']),
                tuple(sorted(st.session_state.get('selected_files', []))),
                repr(st.session_state.get('applied_filters', [])),
            )
            decomp_em = memoize(
                "emcee_flux_decomp", decomp_em_sig,
                lambda: decompose_model_flux(oim, er['best_emcee_model'], data),
            )
            fig_flux_em = plot_flux_decomposition(decomp_em, data)
            safe_pyplot(st, fig_flux_em, use_container_width=True)
        except Exception as exc:
            st.warning(f"FLUXDATA: {exc}")

    # ── WALKERS ───────────────────────────────────────────────────────
    with tab_walk:
        st.caption(
            f"Uses the same discard/thin/χ² lim factor as \"🔧 Refine results\" above "
            f"(discard={er.get('discard', 0)}, thin={er.get('thin', 1)}, "
            f"χ² lim factor={er.get('chi2limfact', 20)})."
        )
        try:
            # walkersPlot() reads the full (discard/thin-filtered) chain
            # from the HDF5-backed sampler — memoized on exactly what it
            # depends on (the fitter object + the three refine params;
            # "No adjustable parameters" elsewhere on this tab doesn't
            # apply here, these three do matter).
            walk_sig = (id(er['lmfit']), er.get('discard', 0), er.get('thin', 1), er.get('chi2limfact', 20))
            fw, _ = memoize(
                "emcee_walkers_plot", walk_sig,
                lambda: er['lmfit'].walkersPlot(
                    discard=er.get('discard', 0), thin=er.get('thin', 1),
                    chi2limfact=er.get('chi2limfact', 20),
                ),
            )
            safe_pyplot(st, fw, use_container_width=True)
        except Exception as exc:
            st.warning(f"Walkers: {exc}")

    # ── CORNER PLOT ───────────────────────────────────────────────────
    with tab_corner:
        st.caption(
            f"Uses the same discard/thin/χ² lim factor as \"🔧 Refine results\" above "
            f"(discard={er.get('discard', 0)}, thin={er.get('thin', 1)}, "
            f"χ² lim factor={er.get('chi2limfact', 20)})."
        )
        try:
            # `chi2limfact` (not the old `dchi2limfact`, an unrecognized
            # kwarg that cornerPlot's **kwargs silently swallowed — the
            # plot always used its hardcoded default chi2limfact=20,
            # never the 5 this call intended).
            corner_sig = (id(er['lmfit']), er.get('discard', 0), er.get('thin', 1), er.get('chi2limfact', 20))
            fc, _ = memoize(
                "emcee_corner_plot", corner_sig,
                lambda: er['lmfit'].cornerPlot(
                    discard=er.get('discard', 0), thin=er.get('thin', 1),
                    chi2limfact=er.get('chi2limfact', 20),
                ),
            )
            safe_pyplot(st, fc, use_container_width=True)
        except Exception as exc:
            st.warning(f"Corner: {exc}")

    # ── Download all results as a zip ───────────────────────────────────
    st.markdown("---")
    # model_to_use comes from a selectbox — its widget option list isn't
    # server-enforced, so sanitize before using it in a client-facing filename.
    safe_model_name = re.sub(r'[^A-Za-z0-9_.-]', '_', str(er['model_to_use']))[:100] or "model"
    _render_zip_download(
        zip_key=f"emcee_zip_{id(er)}",
        build_fn=lambda: build_results_zip(
            param_table=tbl_em,
            code=code,
            figures={
                "data_fit_plot": fig_0,
                "model_image":   fig_img,
                "walkers_plot":  fw,
                "corner_plot":   fc,
            },
            extra_files={
                "activity_log.txt": get_log_text(),
                **_all_models_as_txt(registry),
            },
        ),
        file_name=f"emcee_results_{safe_model_name}.zip",
        log_detail=f"emcee model={er['model_to_use']}",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Helpers internes
# ═══════════════════════════════════════════════════════════════════════════

def _render_dataset_summary() -> None:
    """Lists the selected datasets and the filters currently applied —
    the same information every fit method below uses, shown once instead
    of duplicated per method. Filters are session-wide (st.session_state.
    applied_filters, see pages/data.py's filter workbench), not specific
    to this page."""
    selected = st.session_state.get('selected_files', []) or []
    st.markdown(f"**Datasets** — {len(selected)} selected")
    if not selected:
        st.caption("No dataset selected — go to the Data tab.")
        return
    for fname in selected:
        st.markdown(f"- `{fname}`")

    applied = st.session_state.get('applied_filters', [])
    if not applied:
        st.caption("Filters applied: none.")
        return
    filt_bits = []
    for entry in applied:
        targets = entry["kwargs"].get("targets")
        targets_txt = "all files" if not targets else f"files {targets}"
        filt_bits.append(f"{entry['filter_class']} ({targets_txt})")
    st.caption("Filters applied: " + " · ".join(filt_bits))


def _render_model_summary(model_to_use: str) -> None:
    """Recap, per component, of every parameter's current value, bounds,
    and free/fixed status for the model about to be fit."""
    comps = st.session_state.MODEL.get(model_to_use, {}).get("components", [])
    with st.expander(f"Model components — « {model_to_use} »", expanded=False):
        if not comps:
            st.caption("This model has no components.")
            return
        for c in comps:
            free = set(c.get("free_params", []))
            params = c.get("params", list(c["initial_values"].keys()))
            rows = []
            for p in params:
                lo, hi = c.get("param_ranges", {}).get(p, (None, None))
                interp = c.get("interpolators", {}).get(p, {}).get("enabled", False)
                rows.append({
                    "Parameter": p,
                    "Value":     c["initial_values"].get(p),
                    "Min":       lo,
                    "Max":       hi,
                    "Free":      "interpolated" if interp else (p in free),
                })
            st.markdown(f"**{c['name']}** ({c['type']})")
            st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_zip_download(zip_key: str, build_fn, file_name: str, log_detail: str) -> None:
    """Button-triggered results-archive generation, in place of the old
    automatic-on-every-rerun build: build_results_zip() PNG-encodes every
    embedded figure and zip-compresses the result — real, non-trivial CPU
    work even with the underlying data itself now memoized (see the perf
    audit) — so it's wasteful to redo it on every Streamlit rerun
    triggered *anywhere* in the app when the user may never click
    Download at all. Generates once on click (with a spinner so a slow
    build reads as "working", not "frozen"), then serves the same bytes
    from session_state on any later rerun without rebuilding.

    `zip_key` should embed the underlying result object's id() (it
    changes identity on every newly completed fit — see the memoize()
    calls elsewhere on this page for the same reasoning) so a stale zip
    from a previous fit is never offered for download; re-running
    "Refine results" doesn't reassign that object, so a previously
    prepared zip stays offered as-is until the user clicks Prepare again
    to pick up the new discard/thin/χ² lim factor.
    """
    if st.button("📦 Prepare results archive (zip)", use_container_width=True, key=f"{zip_key}_prepare"):
        with st.spinner("Preparing your results archive — this can take a moment for a large fit…"):
            st.session_state[zip_key] = build_fn()
    zip_bytes = st.session_state.get(zip_key)
    if zip_bytes is not None:
        st.download_button(
            "⬇️ Download results (zip)",
            data=zip_bytes,
            file_name=file_name,
            mime="application/zip",
            use_container_width=True,
            on_click=lambda: log_event("Results zip downloaded", log_detail),
            key=f"{zip_key}_download",
        )
    else:
        st.caption(
            "Click **Prepare results archive** above to generate a "
            "downloadable zip of these results."
        )


def _grid_map_to_csv(gfit, axes: list[dict]) -> str:
    """Flattens a completed oimFitterRegularGrid's χ² map into a CSV table
    (one row per grid point: each axis' value + the resulting χ²ᵣ) — the
    raw grid data behind `chi2_map.png`, savable independently of the plot."""
    header = [a['name'] for a in axes] + ['chi2r']
    lines = [",".join(header)]
    for idx in np.ndindex(*gfit.gridSize):
        coords = [repr(float(gfit.grid[d][idx[d]])) for d in range(len(axes))]
        chi2 = repr(float(gfit.chi2rMap[idx]))
        lines.append(",".join(coords + [chi2]))
    return "\n".join(lines)


def _all_models_as_txt(registry) -> dict[str, str]:
    """Every model saved this session, in the normalized .txt format
    (core/model_export.py) importable back via Modelling > Import model —
    bundled into every result zip so a download carries the full model
    library, not just the one model this particular fit used.

    Called from every populated result section (chi2/grid/emcee) on
    every rerun (see their own memoize() comments for why) — memoized
    here so it scales with how often the model *library* actually
    changes, not with how many times any result tab happens to render.
    Saving a model always assigns a fresh dict to st.session_state.
    MODEL[name] (pages/modelling.py never mutates an existing entry in
    place), so id()-per-name is a safe, cheap signature of "did any
    model actually change since last time".
    """
    models_sig = tuple(sorted(
        (name, id(model_dict)) for name, model_dict in st.session_state.MODEL.items()
    ))
    return memoize(
        "all_models_as_txt", models_sig,
        lambda: {
            f"models/{name}.txt": model_to_txt(model_dict, registry)
            for name, model_dict in st.session_state.MODEL.items()
        },
    )

