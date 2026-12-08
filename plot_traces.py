"""
plot_traces.py -- per-policy and combined charging time-series figures.

Usage:
    python plot_traces.py --trace-dir diagnostics_hybrid_seed11_tier43
    python plot_traces.py --trace-dir traces --out figures

Expects one CSV per policy containing per-timestep rows. Column names are
matched loosely (case-insensitive, first hit wins):
    time    : t, step, time_s, time
    soc     : soc, SOC
    current : i_pack, current, I, i_cell
    t_core  : t_core, tcore, core_temp, T_core
    t_surf  : t_surf, tsurf, surface_temp   (optional)
    tariff  : tariff, tau                   (optional, shades cheap window)
    cost    : cost_cum, cum_cost, cost      (cumulative; if per-step, cumsum'd)
Policy name is taken from the filename stem (e.g. trace_hybrid.csv -> hybrid).
"""
import argparse, glob, os, re, sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "font.family": "serif",
                     "axes.grid": True, "grid.alpha": 0.3})

ALIASES = {
    "time":    ["time_s", "time_hr", "time", "t", "step"],
    "soc":     ["xnext_soc", "rl_obs_soc", "pack_obs_soc", "soc"],
    "current": ["pack_obs_ipack_actual", "action_i_pack_cmd", "rl_obs_ipack",
                "i_pack", "current"],
    "t_core":  ["tcore_c", "t_core", "tcore", "core_temp"],
    "t_surf":  ["tsurface_c", "t_surf", "tsurf", "surface_temp"],
    "tariff":  ["tariff_rs_per_kwh", "tariff", "tau", "rl_obs_tariff"],
    "cost":    ["cumulative_cost_rs", "cost_cum", "cum_cost", "step_cost_rs",
                "cost"],
}

COLORS = {"hybrid": "#1a7f37", "learned": "#cf222e", "const_100a": "#0969da",
          "const_200a": "#8250df", "cc_cv": "#bf8700", "rule_based": "#57606a"}


def find_col(df, key):
    low = {c.lower(): c for c in df.columns}
    for a in ALIASES[key]:
        if a in low:
            return low[a]
    return None


def load_trace(path):
    df = pd.read_csv(path)
    cols = {k: find_col(df, k) for k in ALIASES}
    missing = [k for k in ("time", "soc", "current", "t_core") if cols[k] is None]
    if missing:
        print(f"  SKIP {os.path.basename(path)}: missing {missing} "
              f"(have: {list(df.columns)})")
        return None
    out = pd.DataFrame()
    tcol = cols["time"]
    t = df[tcol].to_numpy(dtype=float)
    n = tcol.lower()
    if n == "time_s":
        t = t / 60.0                       # seconds -> minutes
    elif n == "time_hr":
        t = t * 60.0                       # hours -> minutes
    elif n in ("step", "t"):
        t = t * 1.0                        # steps @ 60 s -> minutes
    out["t_min"] = t
    out["soc"] = df[cols["soc"]]
    out["current"] = df[cols["current"]]
    out["t_core"] = df[cols["t_core"]]
    out["t_surf"] = df[cols["t_surf"]] if cols["t_surf"] else np.nan
    out["tariff"] = df[cols["tariff"]] if cols["tariff"] else np.nan
    c = df[cols["cost"]].to_numpy(dtype=float) if cols["cost"] else np.zeros(len(df))
    # if cost is per-step (non-monotone), accumulate it
    if cols["cost"] and not np.all(np.diff(c) >= -1e-9):
        c = np.cumsum(c)
    out["cost"] = c
    return out


def charge_time_min(tr, target=0.90):
    hit = tr.index[tr["soc"] >= target - 1e-6]
    return tr.loc[hit[0], "t_min"] if len(hit) else np.nan


def plot_single(name, tr, outdir):
    fig, ax = plt.subplots(4, 1, figsize=(7, 9), sharex=True)
    ct = charge_time_min(tr)
    ax[0].plot(tr.t_min, tr.soc, color="#1a7f37", lw=1.6)
    ax[0].axhline(0.9, ls="--", c="gray", lw=0.8)
    if not np.isnan(ct):
        ax[0].axvline(ct, ls=":", c="k", lw=0.8)
        ax[0].annotate(f"target @ {ct:.0f} min", (ct, 0.55), fontsize=8,
                       xytext=(6, 0), textcoords="offset points")
    ax[0].set_ylabel("SOC")

    ax[1].plot(tr.t_min, tr.current, color="#0969da", lw=1.2)
    ax[1].set_ylabel("Current (A)")

    ax[2].plot(tr.t_min, tr.t_core, color="#cf222e", lw=1.4, label="core")
    if tr.t_surf.notna().any():
        ax[2].plot(tr.t_min, tr.t_surf, color="#bf8700", lw=1.2, label="surface")
    ax[2].axhline(50, ls="--", c="k", lw=0.8, label="50 C limit")
    ax[2].set_ylabel("Temp (C)"); ax[2].legend(fontsize=8)

    ax[3].plot(tr.t_min, tr.cost, color="#8250df", lw=1.4)
    ax[3].set_ylabel("Cum. cost (Rs)"); ax[3].set_xlabel("Time (min)")

    if tr.tariff.notna().any():          # shade cheap-tariff spans on all panels
        cheap = tr.tariff <= tr.tariff.min() + 1e-9
        for a in ax:
            a.fill_between(tr.t_min, *a.get_ylim(), where=cheap,
                           color="green", alpha=0.06, lw=0)

    fig.suptitle(f"{name} -- charging trace"
                 + ("" if np.isnan(ct) else f" (target in {ct:.0f} min)"))
    fig.tight_layout()
    p = os.path.join(outdir, f"trace_{name}.png")
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {p}")


def plot_combined(traces, outdir):
    fig, ax = plt.subplots(4, 1, figsize=(7.5, 10), sharex=True)
    rows = []
    for name, tr in traces.items():
        c = COLORS.get(name.lower(), None)
        ax[0].plot(tr.t_min, tr.soc, lw=1.4, label=name, color=c)
        ax[1].plot(tr.t_min, tr.current, lw=1.1, label=name, color=c)
        ax[2].plot(tr.t_min, tr.t_core, lw=1.3, label=name, color=c)
        ax[3].plot(tr.t_min, tr.cost, lw=1.3, label=name, color=c)
        ct = charge_time_min(tr)
        rows.append((name, ct, tr.t_core.max(), tr.cost.iloc[-1]))
    ax[0].axhline(0.9, ls="--", c="gray", lw=0.8); ax[0].set_ylabel("SOC")
    ax[1].set_ylabel("Current (A)")
    ax[2].axhline(50, ls="--", c="k", lw=0.8); ax[2].set_ylabel("Core temp (C)")
    ax[3].set_ylabel("Cum. cost (Rs)"); ax[3].set_xlabel("Time (min)")
    ax[0].legend(fontsize=8, ncol=3)
    fig.suptitle("All policies -- combined charging trace")
    fig.tight_layout()
    p = os.path.join(outdir, "trace_all_policies.png")
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {p}\n")
    print(f"{'policy':<14}{'t_charge(min)':>14}{'peak_Tcore':>12}{'final_cost':>12}")
    for n, ct, pt, fc in rows:
        cts = f"{ct:.0f}" if not np.isnan(ct) else "n/a"
        print(f"{n:<14}{cts:>14}{pt:>12.1f}{fc:>12.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True,
                    help="directory containing per-policy trace CSVs")
    ap.add_argument("--out", default="figures", help="output directory")
    ap.add_argument("--pattern", default="*.csv")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.trace_dir, args.pattern)))
    if not files:
        sys.exit(f"No CSVs matching {args.pattern} in {args.trace_dir}")

    traces = {}
    for f in files:
        name = re.sub(r"^(workflow_trace_|trace_|policy_)", "",
                      os.path.splitext(os.path.basename(f))[0])
        name = re.sub(r"_tier\d+_h\d+$", "", name)
        tr = load_trace(f)
        if tr is not None:
            traces[name] = tr
            plot_single(name, tr, args.out)
    if len(traces) > 1:
        plot_combined(traces, args.out)
    elif not traces:
        sys.exit("No usable trace files found -- check column names above.")


if __name__ == "__main__":
    main()