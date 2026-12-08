#!/usr/bin/env python
# plot_solar_vs_nonsolar.py
# Tariff-awareness figure: same fast charge (SOC 0.2 -> 0.9, tier 43), two regimes.
#   Solar start (12:00)     -> 1.0x throttle, KSERC cheap tariff
#   Non-solar start (20:00) -> 0.8x throttle, KSERC expensive tariff
# Shows current, SOC, cumulative cost, and the core/surface thermal trace per regime.
#
# Run from project root:
#   python scripts/plot_solar_vs_nonsolar.py
#
# Reads the two trace CSVs already generated:
#   results/workflow_trace_hybrid_tier43_h12.csv   (solar)
#   results/workflow_trace_hybrid_tier43_h20.csv   (non-solar)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES  = os.path.join(ROOT, "results")

SOLAR_CSV    = os.path.join(RES, "workflow_trace_hybrid_tier43_h12.csv")
NONSOLAR_CSV = os.path.join(RES, "workflow_trace_hybrid_tier43_h20.csv")
OUT_PDF      = os.path.join(RES, "fig_solar_vs_nonsolar.pdf")

SOC_TARGET = 0.90
T_LIMIT_C  = 50.0          # tcell_max
T_CLAMP_C  = 0.99 * 50.0   # 49.5 C hard-clamp ceiling

# ---- column autodetect (names confirmed from trace header, with fallbacks) ----
def pick(df, *cands):
    for c in cands:
        if c in df.columns:
            return c
    raise KeyError(f"none of {cands} in columns: {list(df.columns)}")

def load(path, label):
    df = pd.read_csv(path)
    t   = df[pick(df, "time_hr")].astype(float).values * 60.0      # minutes
    soc = df[pick(df, "xnext_SOC", "obs_cell_SOC", "rl_obs_SOC")].astype(float).values
    icmd= df[pick(df, "action_I_pack_cmd")].astype(float).values
    tcore = df[pick(df, "Tcore_C")].astype(float).values
    tsurf = df[pick(df, "Tsurface_C")].astype(float).values
    # per-step cost: try a direct column, else reconstruct from tariff * energy
    try:
        cost_col = pick(df, "cost_rs_step", "step_cost_rs", "cost_rs")
        cum_cost = np.cumsum(df[cost_col].astype(float).values)
    except KeyError:
        # reconstruct: energy[kWh] = Vpack * I * dt / 3.6e6 ; cost = energy * tariff
        tariff = df[pick(df, "tariff_rs_per_kwh", "tariff_rs_kwh")].astype(float).values
        vpack  = df[pick(df, "pack_obs_Vpack", "rl_obs_Vpack")].astype(float).values
        iact   = df[pick(df, "pack_obs_Ipack_actual", "action_I_pack_cmd")].astype(float).values
        dt_s   = np.gradient(df[pick(df, "time_s")].astype(float).values)
        e_kwh  = vpack * iact * dt_s / 3.6e6
        cum_cost = np.cumsum(e_kwh * tariff)
    return dict(label=label, t=t, soc=soc, icmd=icmd, tcore=tcore,
                tsurf=tsurf, cost=cum_cost)

solar = load(SOLAR_CSV,    "Solar start (12:00, 1.0x)")
nonsl = load(NONSOLAR_CSV, "Non-solar start (20:00, 0.8x)")

C_SOLAR = "#1b7837"   # green
C_NONSL = "#762a83"   # purple

plt.rcParams.update({
    "font.size": 8, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
})

fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6))  # IEEEtran double-column width
(axI, axSOC), (axC, axT) = ax

# ---- (a) charging current ----
axI.plot(solar["t"], solar["icmd"], color=C_SOLAR, lw=1.2)
axI.plot(nonsl["t"], nonsl["icmd"], color=C_NONSL, lw=1.2)
axI.set_ylabel("pack current $I_{cmd}$ (A)")
axI.set_xlabel("time (min)")
axI.set_title("(a) charging current", fontsize=8, loc="left")
axI.set_ylim(0, 210)

# ---- (b) SOC ----
axSOC.plot(solar["t"], solar["soc"], color=C_SOLAR, lw=1.2)
axSOC.plot(nonsl["t"], nonsl["soc"], color=C_NONSL, lw=1.2)
axSOC.axhline(SOC_TARGET, color="k", ls="--", lw=0.8)
axSOC.text(axSOC.get_xlim()[1]*0.98, SOC_TARGET+0.01, "target 0.90",
           ha="right", va="bottom", fontsize=7)
axSOC.set_ylabel("SOC")
axSOC.set_xlabel("time (min)")
axSOC.set_title("(b) state of charge", fontsize=8, loc="left")
axSOC.set_ylim(0.15, 0.95)

# ---- (c) cumulative cost (the money panel) ----
axC.plot(solar["t"], solar["cost"], color=C_SOLAR, lw=1.4)
axC.plot(nonsl["t"], nonsl["cost"], color=C_NONSL, lw=1.4)
axC.set_ylabel("cumulative cost (Rs)")
axC.set_xlabel("time (min)")
axC.set_title("(c) energy cost", fontsize=8, loc="left")
# annotate final costs
axC.annotate(f"Rs {solar['cost'][-1]:.0f}", (solar["t"][-1], solar["cost"][-1]),
             color=C_SOLAR, fontsize=7, ha="right", va="bottom")
axC.annotate(f"Rs {nonsl['cost'][-1]:.0f}", (nonsl["t"][-1], nonsl["cost"][-1]),
             color=C_NONSL, fontsize=7, ha="right", va="top")

# ---- (d) thermal: core + surface, both regimes ----
axT.plot(solar["t"], solar["tcore"], color=C_SOLAR, lw=1.2)
axT.plot(solar["t"], solar["tsurf"], color=C_SOLAR, lw=1.0, ls=":")
axT.plot(nonsl["t"], nonsl["tcore"], color=C_NONSL, lw=1.2)
axT.plot(nonsl["t"], nonsl["tsurf"], color=C_NONSL, lw=1.0, ls=":")
axT.axhline(T_CLAMP_C, color="r", ls="--", lw=0.8)
axT.text(axT.get_xlim()[1]*0.98, T_CLAMP_C-0.4, f"clamp {T_CLAMP_C:.1f}$^\\circ$C",
         ha="right", va="top", fontsize=7, color="r")
axT.set_ylabel("temperature ($^\\circ$C)")
axT.set_xlabel("time (min)")
axT.set_title("(d) core (solid) vs surface (dotted)", fontsize=8, loc="left")

# ---- shared legend ----
handles = [
    Line2D([0],[0], color=C_SOLAR, lw=1.4, label="Solar 12:00 (1.0x, cheap)"),
    Line2D([0],[0], color=C_NONSL, lw=1.4, label="Non-solar 20:00 (0.8x, expensive)"),
]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
           fontsize=8, bbox_to_anchor=(0.5, 1.02))

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"wrote {OUT_PDF}")
print(f"solar final cost   = Rs {solar['cost'][-1]:.2f}")
print(f"nonsolar final cost= Rs {nonsl['cost'][-1]:.2f}")
print(f"savings in solar   = Rs {nonsl['cost'][-1]-solar['cost'][-1]:.2f} "
      f"({100*(1-solar['cost'][-1]/nonsl['cost'][-1]):.0f}% cheaper)")