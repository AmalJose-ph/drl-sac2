#!/usr/bin/env python3
# =============================================================
# plot_workflow.py -- IEEE-style multi-panel figure for one EVCS-DRL
# workflow trace CSV (scripts/evaluate.py --trace). Plotting only -- reads
# a trace CSV, does not touch physics/reward/training or re-run the env.
#
# USAGE
#   python scripts/plot_workflow.py results/workflow_trace_hybrid_tier43_h6.csv
#   python scripts/plot_workflow.py results/workflow_trace_hybrid_tier43_h19.csv
#
# policy/ambient_tier/start_hour for the output filename and title are read
# straight from the CSV's own columns (not parsed from the input filename),
# so the figure name always matches the data that produced it.
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")

SOC_TARGET = 0.90
THERMAL_LIMIT_C = 50.0
SOLAR_START_HOUR = 9.0
SOLAR_END_HOUR = 16.0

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


def load_trace(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no data rows.")
    cols = {}
    for key in rows[0]:
        raw = [r[key] for r in rows]
        try:
            cols[key] = np.array([float(v) for v in raw], dtype=np.float64)
        except ValueError:
            cols[key] = np.array(raw)  # non-numeric columns: policy, done, success
    return cols


def _solar_spans(time_hr, clock_hour):
    """(t_start, t_end) sub-intervals of `time_hr` where clock_hour falls in
    the solar window -- avoids axvspan wrap-around artifacts at midnight."""
    mask = (clock_hour >= SOLAR_START_HOUR) & (clock_hour < SOLAR_END_HOUR)
    spans = []
    in_span = False
    start = None
    for i, m in enumerate(mask):
        if m and not in_span:
            start = time_hr[i]
            in_span = True
        elif not m and in_span:
            spans.append((start, time_hr[i - 1]))
            in_span = False
    if in_span:
        spans.append((start, time_hr[-1]))
    return spans


def plot_workflow(csv_path):
    d = load_trace(csv_path)
    t = d["time_hr"]
    policy = str(d["policy"][0])
    ambient_tier = int(round(float(d["ambient_tier"][0])))
    start_hour = int(round(float(d["start_hour"][0])))

    solar_reachable = bool(((d["clock_hour"] >= SOLAR_START_HOUR) &
                             (d["clock_hour"] < SOLAR_END_HOUR)).any())

    with plt.rc_context(IEEE_RC):
        fig, axes = plt.subplots(6, 1, figsize=(7.16, 10.5), sharex=True)
        ax_soc, ax_i, ax_t, ax_cost, ax_heat, ax_soh = axes

        # ---- 1. SOC vs time ----
        ax_soc.plot(t, d["rl_obs_SOC"], color="#1f4e79", label="SOC")
        ax_soc.axhline(SOC_TARGET, color="#c62828", ls="--", lw=1.0,
                        label=f"target SOC={SOC_TARGET:.2f}")
        ax_soc.set_ylabel("SOC")
        ax_soc.legend(loc="lower right")

        # ---- 2. charging current and tariff vs time ----
        ax_i.plot(t, d["pack_obs_Ipack_actual"], color="#1f4e79", label="I_pack (A)")
        ax_i.set_ylabel("I_pack (A)", color="#1f4e79")
        ax_i.tick_params(axis="y", labelcolor="#1f4e79")
        for h0, h1 in _solar_spans(t, d["clock_hour"]):
            ax_i.axvspan(h0, h1, color="gold", alpha=0.15)
        ax_i2 = ax_i.twinx()
        ax_i2.plot(t, d["tariff_rs_per_kwh"], color="#b8860b", lw=1.0, ls="-.",
                   label="tariff (Rs/kWh)")
        ax_i2.set_ylabel("tariff (Rs/kWh)", color="#b8860b")
        ax_i2.tick_params(axis="y", labelcolor="#b8860b")

        if not solar_reachable:
            ax_i.annotate(
                "solar window unreachable → immediate charge\n(correct null case)",
                xy=(0.5, 0.92), xycoords="axes fraction", ha="center", va="top",
                fontsize=7, style="italic",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff8dc", ec="#b8860b", lw=0.8))

        # ---- 3. temperature vs time ----
        ax_t.plot(t, d["Tcore_C"], color="#c62828", label="T_core")
        ax_t.plot(t, d["Tsurface_C"], color="#2e7d32", label="T_surface")
        ax_t.plot(t, d["Tambient_C"], color="#555555", lw=1.0, ls=":", label="T_ambient")
        ax_t.axhline(THERMAL_LIMIT_C, color="black", ls="--", lw=1.0,
                     label=f"safety limit {THERMAL_LIMIT_C:.0f}°C")
        ax_t.set_ylabel("Temp (°C)")
        ax_t.legend(loc="upper right", ncol=2)

        # ---- 4. cost vs time ----
        ax_cost.plot(t, d["cumulative_cost_rs"], color="#1f4e79", label="cumulative cost (Rs)")
        ax_cost.set_ylabel("cumulative cost (Rs)", color="#1f4e79")
        ax_cost.tick_params(axis="y", labelcolor="#1f4e79")
        ax_cost2 = ax_cost.twinx()
        ax_cost2.plot(t, d["step_cost_rs"], color="#888888", lw=0.8, alpha=0.5,
                      label="step cost (Rs)")
        ax_cost2.set_ylabel("step cost (Rs)", color="#888888")
        ax_cost2.tick_params(axis="y", labelcolor="#888888")

        # ---- 5. heat and resistance ----
        ax_heat.plot(t, d["obs_cell_Qgen"], color="#c62828", label="Q_gen (W)")
        ax_heat.set_ylabel("Q_gen (W)", color="#c62828")
        ax_heat.tick_params(axis="y", labelcolor="#c62828")
        ax_heat2 = ax_heat.twinx()
        ax_heat2.plot(t, d["obs_cell_Rinternal"], color="#6a3d9a", lw=1.0, ls="--",
                      label="R_internal (Ω)")
        ax_heat2.set_ylabel("R_internal (Ω)", color="#6a3d9a")
        ax_heat2.tick_params(axis="y", labelcolor="#6a3d9a")

        # ---- 6. SOH / degradation ----
        # Fixed (NOT auto-scaled) y-limits: at this horizon, SOH moves by
        # <1e-3, far below model resolution -- autoscaling would visually
        # exaggerate noise into a fake trend.
        ax_soh.plot(t, d["obs_cell_SOH"], color="#1f4e79", label="SOH")
        ax_soh.set_ylabel("SOH", color="#1f4e79")
        ax_soh.tick_params(axis="y", labelcolor="#1f4e79")
        ax_soh.set_ylim(0.99, 1.00)
        ax_soh2 = ax_soh.twinx()
        ax_soh2.plot(t, d["obs_cell_Qfade"], color="#2e7d32", lw=1.0, ls="--", label="Q_fade")
        ax_soh2.set_ylabel("Q_fade", color="#2e7d32")
        ax_soh2.tick_params(axis="y", labelcolor="#2e7d32")
        ax_soh.text(0.01, 0.04, "SOH change below model resolution for one episode.",
                    transform=ax_soh.transAxes, fontsize=6.5, style="italic", va="bottom")

        ax_soh.set_xlabel("time (hr)")
        fig.suptitle(f"{policy}: tier={ambient_tier}°C ambient, "
                     f"start_hour={start_hour:02d}:00", fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        os.makedirs(RESULTS_DIR, exist_ok=True)
        base = f"fig_workflow_{policy}_tier{ambient_tier}_h{start_hour}"
        saved = []
        for ext in ("png", "pdf"):
            out = os.path.join(RESULTS_DIR, f"{base}.{ext}")
            fig.savefig(out, dpi=300, bbox_inches="tight")
            saved.append(out)
        plt.close(fig)
    return saved


def main():
    ap = argparse.ArgumentParser(description="Plot one EVCS-DRL workflow trace CSV "
                                              "(see scripts/evaluate.py --trace).")
    ap.add_argument("trace_csv", help="Path to a workflow_trace_*.csv")
    args = ap.parse_args()
    for path in plot_workflow(args.trace_csv):
        print(f"[plot_workflow] wrote {path}")


if __name__ == "__main__":
    main()
