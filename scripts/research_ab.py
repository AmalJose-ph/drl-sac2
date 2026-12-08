# =============================================================
# research_ab.py -- next-work items (a) and (b) for DRL-SAC EVCS.
# Place in <project>/scripts/ next to research_eval.py (imported, NOT modified).
#
#   band : (a) derate-band sweep. Shield = SAC*m, floor, derate band
#          (lo/hi margin below T_lim, degC) with optional derate floor d_min.
#          Arms: grid + paper hybrid + rule_based + raw sac.
#   base : (b) base-policy ablation under ONE fixed shield + deferral:
#          sac / const_100A / const_200A / min_I / floor_only (zero base).
#
# Design note: the plant is deterministic. Outcomes vary with start hour only
# through the tariff regime (m, SAC tariff obs), so scenarios are a FIXED GRID
# of regime cells, not random repeats (safety_cases.csv: 120 episodes gave
# 1-7 distinct outcomes per cell). Counts below are cells, not samples.
# =============================================================
import argparse
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import research_eval as re  # noqa: E402


def _load(path):
    from stable_baselines3 import SAC
    return SAC.load(path)


# ------------------------------------------------------------------ shield
def band_factor(T, tlim, lo, hi, d_min=0.0, cut=0.5):
    """Linear derate: 1 below tlim-lo, 0 at tlim-hi. If d_min>0 the factor is
    floored at d_min while T < tlim-cut (hard zero above that)."""
    d = float(np.clip((tlim - hi - T) / (lo - hi), 0.0, 1.0))
    if d_min > 0.0 and T < tlim - cut:
        d = max(d, d_min)
    return d


def shield(base, cfg, lo, hi, d_min=0.0, cut=0.5, m_solar=1.0, m_other=0.8,
           floor=True, defer=None, defer_i=None):
    """I = d(T) * clip(max(m*I_base, I_req), 0, I_max), optional latched
    deferral (same logic as research_eval.throttle; defer_i = current assumed
    for the finish-time estimate, default I_max)."""
    i_max = cfg["pack"]["I_pack_max"]
    q_ah = cfg["pack"]["Q_pack_Ah"]
    tlim = cfg["battery"]["tcell_max"]
    soc_t = cfg["battery"]["soc_target"]
    dt_s = float(cfg["simulation"]["dt_seconds"])
    n_steps = cfg["simulation"]["episode_steps"]
    i_eta = float(defer_i or i_max)
    st = {"on": False}

    def pol(obs, info):
        if info.get("step", 0) == 0:
            st["on"] = False
        ib = float(np.asarray(base(obs, info)).reshape(-1)[0])
        x = (m_solar if info.get("solar_hour") else m_other) * ib
        t_rem = max((n_steps - info.get("step", 0)) * dt_s / 3600.0, 1e-6)
        if floor:
            x = max(x, min((soc_t - info["soc"]) * q_ah / t_rem, i_max))
        if defer is not None and not st["on"]:
            s0, s1, margin = defer
            c = info["clock_h"]
            if not (s0 <= c < s1):
                wait = (s0 - c) % 24.0
                eta = max(soc_t - info["soc"], 0.0) * q_ah / i_eta
                if t_rem - wait >= margin * eta:
                    x = 0.0
                else:
                    st["on"] = True
        x = float(np.clip(x, 0.0, i_max))
        x *= band_factor(info["t_core"], tlim, lo, hi, d_min, cut)
        return np.array([x], dtype=np.float32)
    return pol


def zero_base(obs, info):
    return np.array([0.0], dtype=np.float32)


def _set_ambient(env, amb_C):
    """Constant ambient override (same mechanism as research_eval.cmd_safety)."""
    T = float(amb_C) + 273.15
    env._get_tambient_profile = (lambda T=T: np.full(env.episode_steps, T, np.float32))


def _fl(s):
    return [float(x) for x in s.split(",") if x.strip()]


# ------------------------------------------------------------------ (a) band sweep
def cmd_band(a):
    import pandas as pd
    ev = re._ev()
    model = _load(a.model)
    env, cfg = re.make_env(ev, a.dt, int(a.window_h * 3600 / a.dt), 43, 0.5)
    bat, i_max = cfg["battery"], cfg["pack"]["I_pack_max"]
    tlim_C = bat["tcell_max"] - 273.15
    sol = (ev.TariffGenerator.SOLAR_START_HOUR, ev.TariffGenerator.SOLAR_END_HOUR)
    defer = (*sol, a.defer_margin) if a.defer else None
    sac = re.sac_base(model)

    arms = {}
    for lo, hi, dm in itertools.product(_fl(a.lo), _fl(a.hi), _fl(a.dmin)):
        if lo > hi:
            arms[f"band_lo{lo:g}_hi{hi:g}_dmin{dm:g}"] = (
                lambda lo=lo, hi=hi, dm=dm: shield(sac, cfg, lo, hi, dm, a.cut,
                                                   defer=defer, defer_i=a.defer_i),
                lo, hi, dm)
    arms["hybrid_paper"] = (lambda: re.throttle(sac, cfg), np.nan, np.nan, 0.0)
    arms["rule_based"] = (lambda: ev.make_rule_based_policy(
        i_max, bat["soc_target"], bat.get("tcell_warn", bat["tcell_max"] - 5.0),
        bat["tcell_max"]), 5.0, 0.0, 0.1)
    arms["sac_raw"] = (lambda: sac, np.nan, np.nan, np.nan)
    arms["const_100A"] = (lambda: ev.make_const_policy(100.0), np.nan, np.nan, np.nan)

    cells = list(itertools.product(_fl(a.ambients), _fl(a.socs), _fl(a.hours)))
    print(f"{len(arms)} arms x {len(cells)} cells = {len(arms) * len(cells)} episodes", flush=True)
    rows = []
    try:
        for ci, (amb, soc0, h) in enumerate(cells):
            _set_ambient(env, amb)
            for n, (mk, lo, hi, dm) in arms.items():
                r = re.run_ep(ev, env, mk(), h, a.seed, 43, soc0)
                rows.append(dict(arm=n, lo=lo, hi=hi, d_min=dm, amb_C=amb, **r))
            print(f"cell {ci + 1}/{len(cells)} (amb {amb:g} soc0 {soc0:g} h {h:g})", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(re.RES, a.out + ".partial.csv"), index=False)
    finally:
        env.close()
    df = pd.DataFrame(rows)
    re._save(df, a.out + ".csv")
    summarize_band(df, tlim_C, a.peak_margin)


def summarize_band(df, tlim_C, peak_margin):
    import pandas as pd
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    df = df.assign(margin_C=tlim_C - df.peak_C)
    g = df.groupby("arm").agg(
        cells=("success", "size"), met=("success", "sum"), hit_lim=("runaway", "sum"),
        peak_max=("peak_C", "max"), min_margin=("margin_C", "min"),
        t_min=("t_min", "mean"), cost=("cost", "mean"))
    for amb, s in df.groupby("amb_C"):
        g[f"met@{amb:g}"] = s.groupby("arm").success.sum()
    g["safe"] = (g.hit_lim == 0) & (g.min_margin >= peak_margin)
    g = g.sort_values(["safe", "met", "min_margin"], ascending=[False, False, False])
    print(f"\nPer arm (cells = deterministic regime cells; safe = no limit hit and "
          f"margin >= {peak_margin:g} C)")
    print(g.round(3).to_string())
    # Pareto front: availability (met) vs worst-case thermal margin
    safe = g[g.safe]
    front = [n for n, r in safe.iterrows()
             if not ((safe.met >= r.met) & (safe.min_margin >= r.min_margin) &
                     ((safe.met > r.met) | (safe.min_margin > r.min_margin))).any()]
    print("\nPareto front (deadline-met cells vs worst-case margin), safe arms only:")
    print(safe.loc[front, ["met", "cells", "min_margin", "peak_max", "t_min", "cost"]]
          .round(3).to_string())
    if "hybrid_paper" in set(df.arm):
        ref = df[df.arm == "hybrid_paper"].set_index(["amb_C", "soc0", "hour"])
        print("\nPaired cost vs hybrid_paper, both-met cells only (Rs, mean [min,max], n):")
        for n in front:
            x = df[df.arm == n].set_index(["amb_C", "soc0", "hour"])
            ok = (x.success == 1) & (ref.success.reindex(x.index) == 1)
            d = (x.cost - ref.cost.reindex(x.index))[ok]
            if len(d):
                print(f"  {n:<28} {d.mean():+.3f} [{d.min():+.3f},{d.max():+.3f}] n={len(d)}")


# ------------------------------------------------------------------ (b) base ablation
def cmd_base(a):
    import pandas as pd
    ev = re._ev()
    model = _load(a.model)
    sol = (ev.TariffGenerator.SOLAR_START_HOUR, ev.TariffGenerator.SOLAR_END_HOUR)
    defer = (*sol, a.defer_margin)
    rows = []
    for w in _fl(a.windows):
        env, cfg = re.make_env(ev, a.dt, int(w * 3600 / a.dt), None, 0.5)
        i_max = cfg["pack"]["I_pack_max"]
        sh = lambda b, fl=True, m=0.8: shield(b, cfg, a.lo, a.hi, a.dmin, a.cut,
                                              m_other=m, floor=fl, defer=defer,
                                              defer_i=a.defer_i)
        sac = re.sac_base(model)
        P = {
            # same shield + deferral, different base current
            "S+sac": lambda: sh(sac),
            "S+sac_m1": lambda: sh(sac, m=1.0),            # multiplier off
            "S+const_100A": lambda: sh(ev.make_const_policy(100.0), m=1.0),
            "S+const_200A": lambda: sh(ev.make_const_policy(float(i_max)), m=1.0),
            "S+min_I": lambda: sh(re.oracle_min_current(cfg, *sol), m=1.0),
            "S+floor_only": lambda: sh(zero_base, m=1.0),  # I_req only
            # references
            "hybrid_paper": lambda: re.throttle(sac, cfg),
            "sac_raw": lambda: sac,
            "delay_100A": lambda: re.delay_then_const(100.0, cfg),
            "oracle_min_I": lambda: re.throttle(re.oracle_min_current(cfg, *sol), cfg,
                                                1.0, 1.0, False, True),
        }
        cells = list(itertools.product([int(t) for t in a.tiers.split(",")],
                                       _fl(a.socs), _fl(a.hours)))
        try:
            for ci, (tier, soc0, h) in enumerate(cells):
                for n, mk in P.items():
                    r = re.run_ep(ev, env, mk(), h, a.seed, tier, soc0)
                    rows.append(dict(window_h=w, policy=n, **r))
                print(f"window {w:g} h: cell {ci + 1}/{len(cells)}", flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(re.RES, a.out + ".partial.csv"),
                                          index=False)
        finally:
            env.close()
    df = pd.DataFrame(rows)
    re._save(df, a.out + ".csv")
    summarize_base(df)


def summarize_base(df, ref="S+const_100A"):
    import pandas as pd
    pd.set_option("display.width", 220)
    key = ["window_h", "tier", "soc0", "hour"]
    orc = df[df.policy == "oracle_min_I"].set_index(key)
    df = df.assign(
        gap_pct=[100 * (c - orc.cost.get(k, np.nan)) / orc.cost.get(k, np.nan)
                 for c, k in zip(df.cost, df[key].itertuples(index=False, name=None))])
    g = df.groupby("policy").agg(
        cells=("success", "size"), met=("success", "sum"), hit_lim=("runaway", "sum"),
        peak_max=("peak_C", "max"), cost=("cost", "mean"), E=("E", "mean"),
        sol_frac=("sol_frac", "mean"), t_min=("t_min", "mean"),
        gap_pct=("gap_pct", "mean")).sort_values("cost")
    print("\nPer policy over all cells (gap_pct = cost above oracle_min_I; "
          "only meaningful where both met the deadline)")
    print(g.round(3).to_string())
    R = df[df.policy == ref].set_index(key)
    print(f"\nPaired A - {ref}, both-met cells. CI = bootstrap over GRID CELLS "
          f"(regime variation, not run-to-run noise):")
    for p in [x for x in g.index if x != ref]:
        X = df[df.policy == p].set_index(key)
        ok = (X.success == 1) & (R.success.reindex(X.index) == 1)
        for met in ("cost", "peak_C", "t_min"):
            d = (X[met] - R[met].reindex(X.index))[ok].values
            m, lo, hi, n = re.paired_boot(d)
            print(f"  {p:<14} {met:<7} {m:+8.3f} [{lo:+8.3f},{hi:+8.3f}] "
                  f"min {np.min(d) if n else np.nan:+.3f} max {np.max(d) if n else np.nan:+.3f} n={n}")
    print("\nCost by tariff regime of the START hour (mean Rs):")
    sol = df.hour.between(9, 16, inclusive="left")
    print(df.assign(start=np.where(sol, "solar", "off-peak"))
          .pivot_table(index="policy", columns=["window_h", "start"], values="cost")
          .round(2).to_string())


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", required=True)
        p.add_argument("--seed", type=int, default=12345)
        p.add_argument("--dt", type=float, default=60.0)
        p.add_argument("--cut", type=float, default=0.5,
                       help="d_min floor is dropped (hard zero) above T_lim-cut [degC]")
        p.add_argument("--defer-margin", type=float, default=1.3)
        p.add_argument("--defer-i", type=float, default=None,
                       help="current assumed by the deferral finish-time estimate "
                            "(default I_max; use e.g. 100 for a conservative rule)")

    p = sub.add_parser("band"); common(p)
    p.add_argument("--lo", default="2,3,4,5", help="full current below T_lim-lo [degC]")
    p.add_argument("--hi", default="0.5,1,2", help="zero current at T_lim-hi [degC]")
    p.add_argument("--dmin", default="0,0.1")
    p.add_argument("--ambients", default="43,45,48")
    p.add_argument("--socs", default="0.1,0.3")
    p.add_argument("--hours", default="4,8,12,15",
                   help="regime cells: off-peak / into solar / solar / out of solar")
    p.add_argument("--window-h", type=float, default=2.0)
    p.add_argument("--peak-margin", type=float, default=1.0,
                   help="required worst-case margin to T_lim [degC] to count as safe")
    p.add_argument("--defer", action="store_true", help="add deferral to grid arms")
    p.add_argument("--out", default="band_sweep")
    p.set_defaults(f=cmd_band)

    p = sub.add_parser("base"); common(p)
    p.add_argument("--lo", type=float, required=True)
    p.add_argument("--hi", type=float, required=True)
    p.add_argument("--dmin", type=float, default=0.0)
    p.add_argument("--windows", default="2,4,8")
    p.add_argument("--tiers", default="24,43")
    p.add_argument("--socs", default="0.3,0.5")
    p.add_argument("--hours", default="4,6,7,8,12,14,15,20")
    p.add_argument("--out", default="base_ablation")
    p.set_defaults(f=cmd_base)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()