#!/usr/bin/env python3
# =============================================================
# plot_comparison.py -- Policy-comparison figures for the EVCS-DRL project.
# Amal Joseph & Benat Shaji | CUSAT 2026
#
# Produces presentation-ready figures from eval results you PASTE IN below
# (no re-running needed -- just edit the RESULTS dict with your numbers).
#
#   Figure 1: grouped bars -- success / cost / peak-temp per policy
#   Figure 2: Pareto scatter -- cost vs peak-temp (successful policies)
#   Figure 3: curriculum progression -- peak-temp & cost across stages A/B/C
#
# USAGE:  edit the RESULTS / CURRICULUM dicts, then:
#         python plot_comparison.py
#
# DEPS:   pip install matplotlib --break-system-packages
# =============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# =============================================================
# Eval results -- Stage B thermal curriculum, 43 C ambient, n=20 episodes
# Model: sac_evcs_20260623_100650_rc_B_thermal_final
# =============================================================
RESULTS = {
    # policy        success%  cost_Rs  peakT_C  finalSOC
    "DRL (ours)":   (100.0,   95.78,   47.5,    0.900),
    "const 100A":   (100.0,   94.48,   45.5,    0.900),
    "const 200A":   (100.0,   88.93,   48.9,    0.900),
    "CC-CV":        (  0.0,   73.58,   45.0,    0.821),
    "rule-based":   (100.0,  104.96,   46.6,    0.900),
}

# Curriculum progression: DRL policy evaluated at 43 C after each stage.
# Stage A numbers are from the earlier rc_A_soc model eval.
# Stage C: fill in after training completes.
CURRICULUM = {
    # stage            success%  cost_Rs  peakT_C
    "B: +thermal":      (100.0,   95.78,   47.5),
    "A: SOC only":      (100.0,   90.78,   48.1),
    # "C: +tariff":     (  ?,      ?,       ?  ),   # fill after Stage C
}

TITLE_TAG = "43°C ambient | soc_init=0.50 | n=20 episodes | Stage B thermal"


# ----------------------------------------------------------
def fig_grouped_bars(out="cmp_bars.png"):
    policies = list(RESULTS.keys())
    succ = [RESULTS[p][0] for p in policies]
    cost = [RESULTS[p][1] for p in policies]
    peak = [RESULTS[p][2] for p in policies]
    x = np.arange(len(policies))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    # highlight DRL bar
    colors = ["#c0392b" if "DRL" in p else "#5f6caf" for p in policies]

    axes[0].bar(x, succ, color=colors)
    axes[0].set_title("Success rate (%)"); axes[0].set_ylim(0, 105)
    axes[0].axhline(90, color="grey", ls="--", lw=0.8)

    axes[1].bar(x, cost, color=colors)
    axes[1].set_title("Energy cost (Rs)")

    axes[2].bar(x, peak, color=colors)
    axes[2].set_title("Peak core temp (C)")
    axes[2].axhline(50, color="red", ls="--", lw=0.9, label="50 C limit")
    axes[2].set_ylim(40, 52); axes[2].legend(loc="lower right", fontsize=8)

    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(policies, rotation=30, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Policy comparison  ({TITLE_TAG})", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"wrote {out}"); plt.close(fig)


def fig_pareto(out="cmp_pareto.png"):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for p, (s, c, t, fs) in RESULTS.items():
        if s < 50:   # only successful policies on the frontier plot
            ax.scatter(c, t, marker="x", s=80, color="grey")
            ax.annotate(f"{p}\n(fails)", (c, t), fontsize=8, color="grey",
                        xytext=(5, 5), textcoords="offset points")
            continue
        is_drl = "DRL" in p
        ax.scatter(c, t, s=140 if is_drl else 90,
                   color="#c0392b" if is_drl else "#5f6caf",
                   edgecolor="black", zorder=3, marker="*" if is_drl else "o")
        ax.annotate(p, (c, t), fontsize=9,
                    xytext=(6, 6), textcoords="offset points",
                    fontweight="bold" if is_drl else "normal")
    ax.set_xlabel("Energy cost (Rs)  -- lower better")
    ax.set_ylabel("Peak core temperature (C)  -- lower better")
    ax.axhline(50, color="red", ls="--", lw=0.9, label="50 C thermal limit")
    ax.set_title(f"Cost-vs-temperature trade-off\n({TITLE_TAG})")
    ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"wrote {out}"); plt.close(fig)


def fig_curriculum(out="cmp_curriculum.png"):
    stages = list(CURRICULUM.keys())
    cost = [CURRICULUM[s][1] for s in stages]
    peak = [CURRICULUM[s][2] for s in stages]
    succ = [CURRICULUM[s][0] for s in stages]
    x = np.arange(len(stages))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, peak, "o-", color="#c0392b", lw=2, label="peak core temp (C)")
    ax.set_ylabel("Peak core temp (C)", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels([stages[i] for i in range(len(stages))], rotation=10, ha="center")
    ax2 = ax.twinx()
    ax2.plot(x, cost, "s--", color="#2e7d32", lw=2, label="energy cost (Rs)")
    ax2.set_ylabel("Energy cost (Rs)", color="#2e7d32")
    for i, s in enumerate(succ):
        ax.annotate(f"{s:.0f}% succ", (x[i], peak[i]), fontsize=8,
                    xytext=(0, 10), textcoords="offset points", ha="center")
    ax.set_title("Reward-curriculum progression (DRL policy, 43 C task)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"wrote {out}"); plt.close(fig)


if __name__ == "__main__":
    fig_grouped_bars()
    fig_pareto()
    fig_curriculum()
    print("\nDone. Edit RESULTS / CURRICULUM dicts with your latest eval numbers,")
    print("then re-run to regenerate the figures.")