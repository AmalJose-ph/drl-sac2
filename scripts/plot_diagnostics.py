#!/usr/bin/env python3
# =============================================================
# plot_diagnostics.py -- Training-progress + charging-trajectory plots
# for the EVCS-DRL SAC project.
# Amal Joseph & Benat Shaji | CUSAT 2026
#
# Produces TWO figures:
#   (A) Training curves  -- ep_rew_mean, success_rate, final_soc_mean,
#       runaway_rate, and per-term rewards vs training steps (from the
#       TensorBoard event files written by train.py into logs/).
#   (B) Charging trajectory -- SOC, pack current, core/surface temperature,
#       and tariff over one deterministic episode of the trained model.
#
# USAGE
#   python plot_diagnostics.py --model models/<run>_final --ambient-tier 43
#   python plot_diagnostics.py --model models/<run>_final --tb-run <run_name>
#
#   --model       : path to saved SAC model (no .zip), for the trajectory plot
#   --tb-run      : (optional) substring of the TensorBoard run dir to pick;
#                   if omitted, uses the most recent run in logs/
#   --ambient-tier: ambient tier for the trajectory rollout (4/24/43)
#   --episode-steps / --soc-init : match how you trained/eval'd
#
# DEPS:  pip install tbparse matplotlib stable-baselines3 --break-system-packages
# =============================================================

import argparse
import os
import sys
import glob
import copy
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")          # file output, no display needed
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root (this file now lives in scripts/)
for s in ("env", "utils"):
    p = os.path.join(ROOT, s)
    if p not in sys.path:
        sys.path.insert(0, p)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LOGS_DIR = os.path.join(ROOT, "logs")
CONFIG_PATH = os.path.join(ROOT, "config", "env_config.yaml")


# ----------------------------------------------------------
# FIGURE A -- training curves from TensorBoard event files
# ----------------------------------------------------------
def plot_training_curves(tb_run=None, out="training_curves.png"):
    try:
        from tbparse import SummaryReader
    except ImportError:
        print("[plot] tbparse not installed: pip install tbparse --break-system-packages")
        return

    # pick the run directory
    run_dirs = [d for d in glob.glob(os.path.join(LOGS_DIR, "*")) if os.path.isdir(d)]
    if not run_dirs:
        print(f"[plot] No run dirs in {LOGS_DIR}")
        return
    if tb_run:
        cand = [d for d in run_dirs if tb_run in os.path.basename(d)]
        run_dir = cand[0] if cand else max(run_dirs, key=os.path.getmtime)
    else:
        run_dir = max(run_dirs, key=os.path.getmtime)
    print(f"[plot] Reading TensorBoard run: {run_dir}")

    reader = SummaryReader(run_dir, pivot=False)
    df = reader.scalars
    if df is None or df.empty:
        print("[plot] No scalars found in event files.")
        return
    tags = sorted(df["tag"].unique())
    print(f"[plot] Found {len(tags)} scalar tags.")

    # tags we care about (SB3 + our EpisodeDiagnostics callback)
    want = {
        "rollout/ep_rew_mean":        ("Episode reward (mean)", "reward"),
        "episode/success_rate":       ("Success rate", "rate"),
        "episode/final_soc_mean":     ("Final SOC (mean)", "soc"),
        "episode/runaway_rate":       ("Thermal-runaway rate", "rate"),
        "reward/r_speed":             ("reward: speed", "term"),
        "reward/r_thermal":           ("reward: thermal", "term"),
        "reward/r_tariff":            ("reward: tariff", "term"),
        "reward/r_degradation":       ("reward: degradation", "term"),
    }
    present = [t for t in want if t in tags]
    if not present:
        print("[plot] None of the expected tags present. Available:")
        for t in tags:
            print("   ", t)
        return

    # layout: top row = headline metrics, bottom = reward terms overlaid
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.28)

    def series(tag):
        sub = df[df["tag"] == tag].sort_values("step")
        return sub["step"].values, sub["value"].values

    # panel 1: ep_rew_mean
    ax = fig.add_subplot(gs[0, 0])
    if "rollout/ep_rew_mean" in present:
        x, y = series("rollout/ep_rew_mean")
        ax.plot(x, y, color="#1f4e79", lw=1.8)
        ax.axhline(0, color="grey", lw=0.7, ls="--")
    ax.set_title("Episode reward (mean)")
    ax.set_xlabel("training step"); ax.grid(alpha=0.3)

    # panel 2: success_rate + final_soc
    ax = fig.add_subplot(gs[0, 1])
    if "episode/success_rate" in present:
        x, y = series("episode/success_rate")
        ax.plot(x, y, color="#2e7d32", lw=1.8, label="success rate")
    ax.set_ylim(-0.05, 1.05); ax.set_ylabel("success rate", color="#2e7d32")
    ax.set_title("Success rate & final SOC"); ax.set_xlabel("training step"); ax.grid(alpha=0.3)
    if "episode/final_soc_mean" in present:
        ax2 = ax.twinx()
        x, y = series("episode/final_soc_mean")
        ax2.plot(x, y, color="#c62828", lw=1.6, ls="--", label="final SOC")
        ax2.axhline(0.90, color="#c62828", lw=0.7, ls=":")
        ax2.set_ylabel("final SOC", color="#c62828"); ax2.set_ylim(0.4, 1.0)

    # panel 3: runaway rate
    ax = fig.add_subplot(gs[0, 2])
    if "episode/runaway_rate" in present:
        x, y = series("episode/runaway_rate")
        ax.plot(x, y, color="#b71c1c", lw=1.6)
    ax.set_ylim(-0.05, 1.05); ax.set_title("Thermal-runaway rate")
    ax.set_xlabel("training step"); ax.grid(alpha=0.3)

    # panel 4 (wide): reward terms overlaid
    ax = fig.add_subplot(gs[1, :])
    colors = {"reward/r_speed": "#2e7d32", "reward/r_thermal": "#1565c0",
              "reward/r_tariff": "#ef6c00", "reward/r_degradation": "#6a1b9a"}
    for tag in ["reward/r_speed", "reward/r_thermal", "reward/r_tariff", "reward/r_degradation"]:
        if tag in present:
            x, y = series(tag)
            ax.plot(x, y, lw=1.5, color=colors[tag], label=tag.split("/")[-1])
    ax.axhline(0, color="grey", lw=0.7, ls="--")
    ax.set_title("Per-term reward contributions (per-step mean)")
    ax.set_xlabel("training step"); ax.legend(loc="best"); ax.grid(alpha=0.3)

    fig.suptitle("SAC training diagnostics", fontsize=13, y=0.98)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"[plot] wrote {out}")
    plt.close(fig)


# ----------------------------------------------------------
# FIGURE B -- charging trajectory of the trained model
# ----------------------------------------------------------
def plot_charging_trajectory(model_path, episode_steps, soc_init, ambient_tier,
                             out="charging_trajectory.png"):
    from stable_baselines3 import SAC
    from evcs_env import EVChargingEnv

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    if episode_steps is not None:
        cfg["simulation"]["episode_steps"] = episode_steps
    if soc_init is not None:
        cfg["battery"]["soc_init"] = soc_init
    if ambient_tier is not None:
        cfg["simulation"]["ambient_tier"] = ambient_tier

    env = EVChargingEnv(config=cfg)
    model = SAC.load(model_path)

    obs, info = env.reset()
    t, soc, ipack, tcore, tsurf, tariff = [], [], [], [], [], []
    done = False
    k = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        k += 1
        t.append(k)
        soc.append(info.get("soc", np.nan))
        ipack.append(info.get("i_pack_actual", np.nan))
        tcore.append(info.get("t_core", np.nan) - 273.15)
        tsurf.append(info.get("t_surface", np.nan) - 273.15)
        tariff.append(info.get("tariff_rs_per_kwh", np.nan))
        done = term or trunc
    env.close()

    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(t, soc, color="#1f4e79", lw=1.8)
    axes[0].axhline(cfg["battery"]["soc_target"], color="green", ls=":", lw=1)
    axes[0].set_ylabel("SOC"); axes[0].set_title(
        f"Charging trajectory (ambient_tier={ambient_tier}, final SOC={soc[-1]:.3f}, {k} steps)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t, ipack, color="#ef6c00", lw=1.4)
    axes[1].set_ylabel("I_pack (A)"); axes[1].grid(alpha=0.3)

    axes[2].plot(t, tcore, color="#b71c1c", lw=1.5, label="core")
    axes[2].plot(t, tsurf, color="#ef6c00", lw=1.2, ls="--", label="surface")
    axes[2].axhline(50, color="red", ls=":", lw=1, label="50 C limit")
    axes[2].set_ylabel("T (C)"); axes[2].legend(loc="best"); axes[2].grid(alpha=0.3)

    axes[3].plot(t, tariff, color="#6a1b9a", lw=1.3)
    axes[3].set_ylabel("tariff (Rs/kWh)"); axes[3].set_xlabel("step (s)")
    axes[3].grid(alpha=0.3)

    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"[plot] wrote {out}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="sac_evcs_20260623_100650_rc_B_thermal_final")
    ap.add_argument("--tb-run", default=None, help="substring to select a TensorBoard run dir")
    ap.add_argument("--ambient-tier", type=int, default=None)
    ap.add_argument("--episode-steps", type=int, default=1200)
    ap.add_argument("--soc-init", type=float, default=0.50)
    args = ap.parse_args()

    plot_training_curves(tb_run=args.tb_run)
    if args.model:
        plot_charging_trajectory(args.model, args.episode_steps, args.soc_init,
                                 args.ambient_tier)
    else:
        print("[plot] --model not given; skipped trajectory plot.")


if __name__ == "__main__":
    main()