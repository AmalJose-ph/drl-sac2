#!/usr/bin/env python3
# =============================================================
# make_ieee_figures.py -- Phase 5: trace instrumentation + IEEE figures
# backing the GATE 3 (ablation, run_ablation.py) and GATE 4 (significance,
# analyze_significance.py) verdicts in results/ablation.txt and
# results/significance*.txt.
#
# Collects one full per-step trajectory (collect_traj=True in
# evaluate.py's run_episode) per policy, per ambient tier, at hour=4 --
# the one start hour common to BOTH gates' "reachable" sets at all three
# tiers (ablation: [2,4,6,8,10,12,14]; significance: [2,4,6,8]). Saves the
# raw traces as CSV (same schema as evaluate.py --save-traj) and renders
# two IEEE-double-column-width (7.16in) multi-panel figures:
#
#   fig_ablation_traces.{png,pdf}      -- GATE 3: rule_sac vs rule_const100
#                                          /200, I_pack & T_core vs time,
#                                          one column per tier. Shows
#                                          rule_sac's current sitting
#                                          between the two flat baselines
#                                          (hence so does its peakT --
#                                          the mechanistic read in
#                                          results/ablation.txt).
#   fig_significance_traces.{png,pdf}  -- GATE 4: learned vs hybrid,
#                                          I_pack & cumulative cost vs
#                                          time, one column per tier. Shows
#                                          the deferral into the solar
#                                          window that produces the
#                                          ~Rs+55 (~47%) saving.
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/ (for bare "import evaluate")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (for "policies.*")
import evaluate as ev  # noqa: E402
from policies.hybrid_controller import HybridController, RuleCappedConstController  # noqa: E402

MODEL = "models/sac_evcs_20260623_100650_rc_B_thermal_final"
TIERS = [43, 24, 4]
HOUR = 4.0
SEED = 11
TRACE_DIR = "results/traces"
FIG_DIR = "results/figures"

IEEE_RC = {
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.2,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 300,
}

POLICY_COLOR = {
    "rule_sac": "#1f4e79", "rule_const100": "#2e7d32", "rule_const200": "#c62828",
    "learned": "#c62828", "hybrid": "#1f4e79",
}
POLICY_LABEL = {
    "rule_sac": "rule+SAC", "rule_const100": "rule+const100A", "rule_const200": "rule+const200A",
    "learned": "learned (raw SAC)", "hybrid": "hybrid (rule+SAC)",
}

TRAJ_FIELDS = ["step", "time_of_day_hr", "i_pack_A", "soc", "t_core_C",
               "t_surface_C", "tariff_rs_kwh", "p_pack_kw", "cost_rs_step"]


def collect_traces_for_tier(tier, model):
    cfg = ev.apply_overrides(ev.load_config(ev.CONFIG_PATH), 480, 0.50, tier, dt_seconds=60)
    soc_target = cfg["battery"]["soc_target"]
    t_limit = cfg["battery"]["tcell_max"]
    dt_h = float(cfg["simulation"]["dt_seconds"]) / 3600.0

    env = ev.EVChargingEnv(config=cfg)
    traces = {}
    try:
        ctx = {
            "i_max": cfg["pack"]["I_pack_max"], "soc_target": soc_target,
            "dt_seconds": cfg["simulation"]["dt_seconds"],
            "episode_steps": cfg["simulation"]["episode_steps"],
            "pack_capacity_Ah": cfg["pack"]["Q_pack_Ah"],
        }
        rule_sac_ctrl = HybridController(model, ctx, debug_steps=0)
        rule_c100_ctrl = RuleCappedConstController(100.0, ctx)
        rule_c200_ctrl = RuleCappedConstController(200.0, ctx)
        hybrid_ctrl = HybridController(model, ctx, debug_steps=0)

        def learned(obs, info):
            a, _ = model.predict(obs, deterministic=True)
            return a

        policies = {
            "rule_sac":      lambda obs, info: rule_sac_ctrl.predict(obs, info=info),
            "rule_const100": lambda obs, info: rule_c100_ctrl.predict(obs, info=info),
            "rule_const200": lambda obs, info: rule_c200_ctrl.predict(obs, info=info),
            "learned":       learned,
            "hybrid":        lambda obs, info: hybrid_ctrl.predict(obs, info=info, deterministic=True),
        }

        with ev.forced_start_hour(HOUR):
            for name, pol in policies.items():
                np.random.seed(SEED)
                traces[name] = ev.run_episode(env, pol, soc_target, collect_traj=True,
                                               dt_h=dt_h, tcell_max_K=t_limit)
    finally:
        env.close()
    return traces


def save_trace_csvs(tier, traces):
    os.makedirs(TRACE_DIR, exist_ok=True)
    for name, r in traces.items():
        fname = os.path.join(TRACE_DIR, f"traj_tier{tier}_{name}_h{int(HOUR):02d}.csv")
        with open(fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRAJ_FIELDS)
            w.writeheader()
            w.writerows(r["traj"])


def _shade_solar(ax):
    ax.axvspan(ev.TariffGenerator.SOLAR_START_HOUR, ev.TariffGenerator.SOLAR_END_HOUR,
               color="gold", alpha=0.2)


def plot_gate3(all_traces):
    with plt.rc_context(IEEE_RC):
        fig, axes = plt.subplots(2, len(TIERS), figsize=(7.16, 4.4), sharex="col")
        for col, tier in enumerate(TIERS):
            ax_i, ax_t = axes[0, col], axes[1, col]
            for name in ("rule_sac", "rule_const100", "rule_const200"):
                traj = all_traces[tier][name]["traj"]
                tod = [p["time_of_day_hr"] for p in traj]
                ax_i.plot(tod, [p["i_pack_A"] for p in traj],
                          color=POLICY_COLOR[name], label=POLICY_LABEL[name])
                ax_t.plot(tod, [p["t_core_C"] for p in traj], color=POLICY_COLOR[name])
            _shade_solar(ax_i); _shade_solar(ax_t)
            ax_i.set_title(f"{tier}°C ambient")
            ax_t.set_xlabel("time of day (hr)")
        axes[0, 0].set_ylabel("I_pack (A)")
        axes[1, 0].set_ylabel("T_core (°C)")
        axes[0, 0].legend(loc="upper right")
        fig.suptitle("GATE 3: rule+SAC current sits between the two flat baselines "
                      "→ so does peakT", fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        os.makedirs(FIG_DIR, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIG_DIR, f"fig_ablation_traces.{ext}"), bbox_inches="tight")
        plt.close(fig)


def plot_gate4(all_traces):
    with plt.rc_context(IEEE_RC):
        fig, axes = plt.subplots(2, len(TIERS), figsize=(7.16, 4.4), sharex="col")
        for col, tier in enumerate(TIERS):
            ax_i, ax_c = axes[0, col], axes[1, col]
            for name in ("learned", "hybrid"):
                traj = all_traces[tier][name]["traj"]
                tod = [p["time_of_day_hr"] for p in traj]
                ax_i.plot(tod, [p["i_pack_A"] for p in traj],
                          color=POLICY_COLOR[name], label=POLICY_LABEL[name])
                cum_cost = np.cumsum([p["cost_rs_step"] for p in traj])
                ax_c.plot(tod, cum_cost, color=POLICY_COLOR[name])
            _shade_solar(ax_i); _shade_solar(ax_c)
            ax_i.set_title(f"{tier}°C ambient")
            ax_c.set_xlabel("time of day (hr)")
        axes[0, 0].set_ylabel("I_pack (A)")
        axes[1, 0].set_ylabel("cumulative cost (Rs)")
        axes[0, 0].legend(loc="upper left")
        fig.suptitle("GATE 4: hybrid defers into the solar window → lower cost "
                      "than raw learned", fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        os.makedirs(FIG_DIR, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIG_DIR, f"fig_significance_traces.{ext}"), bbox_inches="tight")
        plt.close(fig)


def main():
    from stable_baselines3 import SAC
    model = SAC.load(MODEL)

    all_traces = {}
    for tier in TIERS:
        print(f"Collecting traces for tier {tier}C, hour={HOUR:.0f}:00 ...")
        traces = collect_traces_for_tier(tier, model)
        save_trace_csvs(tier, traces)
        all_traces[tier] = traces

    plot_gate3(all_traces)
    plot_gate4(all_traces)
    print(f"\nWrote trace CSVs to {TRACE_DIR}/")
    print(f"Wrote figures to {FIG_DIR}/: fig_ablation_traces.{{png,pdf}}, "
          f"fig_significance_traces.{{png,pdf}}")


if __name__ == "__main__":
    main()
