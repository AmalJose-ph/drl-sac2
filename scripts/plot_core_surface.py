#!/usr/bin/env python3
# =============================================================
# plot_core_surface.py -- single-panel core-vs-surface temperature figure
# for one EVCS-DRL workflow trace CSV (scripts/evaluate.py --trace).
# Plotting only -- reads a trace CSV, does not touch physics/reward/
# training or re-run the env.
#
# USAGE
#   python scripts/plot_core_surface.py results/workflow_trace_hybrid_tier43_h20.csv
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

T_LIMIT_C = 50.0                     # battery.tcell_max, config/env_config.yaml -- keyed on T_core
CLAMP_FRACTION = 0.99                # utils/tariff_rule.py THERMAL_SAFETY_FRACTION
CLAMP_C = CLAMP_FRACTION * (T_LIMIT_C + 273.15) - 273.15

IEEE_RC = {
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 6.3,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.1,
    "axes.grid": True,
    "grid.alpha": 0.25,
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
            cols[key] = np.array(raw)
    return cols


def plot_core_surface(csv_path):
    d = load_trace(csv_path)
    t_min = d["time_hr"] * 60.0
    tcore = d["Tcore_C"]
    tsurf = d["Tsurface_C"]
    i_cmd = d["action_I_pack_cmd"]
    policy = str(d["policy"][0])
    ambient_tier = int(round(float(d["ambient_tier"][0])))
    start_hour = int(round(float(d["start_hour"][0])))

    gap = tcore - tsurf
    i_peak = int(np.argmax(gap))
    peak_gap = gap[i_peak]

    clamp_idx = np.where(i_cmd < 1.0)[0]
    t_clamp = t_min[clamp_idx[0]] if len(clamp_idx) else None

    with plt.rc_context(IEEE_RC):
        fig, ax1 = plt.subplots(figsize=(3.45, 2.7))

        ax1.fill_between(t_min, tsurf, tcore, color="#999999", alpha=0.30,
                          lw=0, label="core-surface gradient")
        ax1.plot(t_min, tcore, color="#c62828", label="$T_{core}$")
        ax1.plot(t_min, tsurf, color="#2e7d32", label="$T_{surface}$")
        ax1.axhline(T_LIMIT_C, color="black", ls="--", lw=1.0)
        ax1.axhline(CLAMP_C, color="black", ls=":", lw=0.8, alpha=0.55)
        ax1.text(t_min[-1], T_LIMIT_C, f" $T_{{limit}}$={T_LIMIT_C:.0f}°C",
                  fontsize=6, ha="left", va="center")
        ax1.text(t_min[-1], CLAMP_C, f" {CLAMP_FRACTION:.2f}$\\times T_{{limit}}$",
                  fontsize=6, ha="left", va="center", alpha=0.7)

        # Peak-gap annotation is independent of whether a hard 0 A clamp
        # instant exists -- a proportional derate may never force exactly
        # 0 A (T_core stays inside the taper band without reaching T_hi),
        # in which case there's no clamp event to mark but the gradient
        # itself is still the headline number.
        gap_label = f"peak gradient $\\Delta T$={peak_gap:.2f}°C"
        if t_clamp is not None:
            ax1.axvline(t_clamp, color="#555555", ls="-.", lw=0.9)
            gap_label = f"clamp engages, t={t_clamp:.1f} min\n" + gap_label
        ax1.annotate(gap_label,
                     xy=(t_min[i_peak], tcore[i_peak]),
                     xytext=(t_min[i_peak] + t_min[-1] * 0.04, tsurf.min() + 0.3),
                     fontsize=6.2, ha="left", va="bottom",
                     arrowprops=dict(arrowstyle="->", lw=0.6, color="#333333"))

        ax1.set_xlabel("Time (min)")
        ax1.set_ylabel("Temperature (°C)")
        ax1.set_ylim(tsurf.min() - 1.5, T_LIMIT_C + 1.0)
        ax1.set_xlim(t_min[0], t_min[-1] * 1.18)

        ax2 = ax1.twinx()
        ax2.plot(t_min, i_cmd, color="#1f4e79", lw=0.6, alpha=0.65,
                  label="$I_{cmd}$")
        ax2.set_ylabel("$I_{cmd}$ (A)", color="#1f4e79")
        ax2.tick_params(axis="y", labelcolor="#1f4e79")
        ax2.set_ylim(0, max(i_cmd.max() * 1.15, 1.0))

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, -0.02),
                   ncol=4, framealpha=0.9, columnspacing=0.9, handlelength=1.4)

        ax1.set_title("Core vs. surface temperature, dual-node model\n"
                       f"(hybrid SAC, tier {ambient_tier})", fontsize=8.5)

        fig.tight_layout(rect=[0, 0.08, 1, 1])

        os.makedirs(RESULTS_DIR, exist_ok=True)
        out_pdf = os.path.join(RESULTS_DIR, "fig_core_surface.pdf")
        out_png = os.path.join(RESULTS_DIR, "fig_core_surface.png")
        fig.savefig(out_pdf, bbox_inches="tight")
        fig.savefig(out_png, dpi=220, bbox_inches="tight")
        plt.close(fig)

    return out_pdf, out_png, dict(peak_gap_C=float(peak_gap),
                                    peak_gap_time_min=float(t_min[i_peak]),
                                    t_core_at_peak_gap=float(tcore[i_peak]),
                                    t_surface_at_peak_gap=float(tsurf[i_peak]),
                                    clamp_engage_time_min=(float(t_clamp) if t_clamp is not None else None))


def main():
    ap = argparse.ArgumentParser(description="Core-vs-surface single-panel figure "
                                              "from a workflow trace CSV.")
    ap.add_argument("trace_csv", help="Path to a workflow_trace_*.csv")
    args = ap.parse_args()
    out_pdf, out_png, stats = plot_core_surface(args.trace_csv)
    print(f"[plot_core_surface] wrote {out_pdf}")
    print(f"[plot_core_surface] wrote {out_png}")
    print(stats)


if __name__ == "__main__":
    main()
