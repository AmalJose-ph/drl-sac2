# =============================================================
# research_eval.py -- fix-plan steps 1-4 for DRL-SAC EVCS.
# Place in <project>/scripts/ next to evaluate.py (imports its helpers).
#
#   billing : dt=1 vs dt=60 consistency, exact-final-step billing
#   ablate  : factorial {multiplier, floor, derate} x {SAC, const100, best-const, true CC-CV}
#   dwell   : plug-in windows straddling 09:00 / 16:00
#   random  : randomized scenarios, N models (training seeds), paired bootstrap CIs
#
# Billing: if env.step() exposes info["dt_eff_s"] (patched env) it is used;
# otherwise the final step's duration is ESTIMATED from the SOC fraction
# (dSOC_last / dSOC-rate of the previous full step). Exact once patched.
# Reported: cost = true cost, cost_env = as logged by env (full final step).
# =============================================================
import argparse
import itertools
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")


# ------------------------------------------------------------------ pure helpers
def dt_eff_s(info, dt_s, soc_prev, soc_now, rate_prev, soc_done):
    if "dt_eff_s" in info:
        return float(info["dt_eff_s"])
    if soc_done and dt_s > 1.0 and rate_prev and rate_prev > 1e-9:
        return float(np.clip((soc_now - soc_prev) / rate_prev, 1.0, dt_s))
    return float(dt_s)


def derate_factor(T, tlim, lo=0.985, hi=0.99):
    return float(np.clip((hi * tlim - T) / ((hi - lo) * tlim), 0.0, 1.0))


def throttle(base, cfg, m_solar=1.0, m_other=0.8, floor=True, derate=True,
             lo=0.985, hi=0.99, band=None, defer=None):
    """I = d(k)*clip(max(m*I_base, I_req), 0, I_max); factors switchable.
    band=(lo_C, hi_C): derate band as margins BELOW the limit in degC (full
      current below T_lim-lo_C, zero at T_lim-hi_C) instead of Kelvin fractions.
    defer=(solar_start, solar_end, margin): idle outside the solar window while
      a full-current finish after the window opens is still feasible; latched
      once charging starts (needs info["clock_h"], injected by run_ep)."""
    i_max = cfg["pack"]["I_pack_max"]
    q_ah = cfg["pack"]["Q_pack_Ah"]
    tlim = cfg["battery"]["tcell_max"]
    soc_t = cfg["battery"]["soc_target"]
    dt_s = float(cfg["simulation"]["dt_seconds"])
    n_steps = cfg["simulation"]["episode_steps"]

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
                eta = max(soc_t - info["soc"], 0.0) * q_ah / i_max
                if t_rem - wait >= margin * eta:
                    x = 0.0                      # safe to wait for solar
                else:
                    st["on"] = True              # deadline binds: charge now
        x = float(np.clip(x, 0.0, i_max))
        if derate:
            T = info["t_core"]
            x *= (derate_factor(T, tlim, lo, hi) if band is None else
                  float(np.clip((tlim - band[1] - T) / (band[0] - band[1]), 0.0, 1.0)))
        return np.array([x], dtype=np.float32)
    return pol


def cc_cv_true(i_max, v_cv, kp):
    """CC at i_max; once V>=v_cv, integral CV loop holds V at v_cv."""
    st = {"i": float(i_max)}

    def pol(obs, info):
        v = info.get("v_pack", 0.0)
        if v >= v_cv or st["i"] < i_max:
            st["i"] = float(np.clip(st["i"] + kp * (v_cv - v), 0.0, i_max))
        return np.array([st["i"]], dtype=np.float32)
    return pol


def delay_then_const(i_c, cfg, margin=1.3):
    """Tariff-aware non-learned reference: idle until solar, or until the
    deadline forces a start (t_rem <= margin * t_needed at i_c)."""
    q_ah = cfg["pack"]["Q_pack_Ah"]
    soc_t = cfg["battery"]["soc_target"]
    dt_s = float(cfg["simulation"]["dt_seconds"])
    n_steps = cfg["simulation"]["episode_steps"]

    st = {"on": False}

    def pol(obs, info):
        if info.get("step", 0) == 0:
            st["on"] = False
        t_rem = (n_steps - info.get("step", 0)) * dt_s / 3600.0
        t_need = max(soc_t - info["soc"], 0.0) * q_ah / i_c
        # LATCH: without it the rule stops again as soon as charging shrinks
        # t_need, rides the line t_rem = margin*t_need and misses by < 1 step.
        st["on"] = st["on"] or t_rem <= margin * t_need
        go = bool(info.get("solar_hour")) or st["on"]
        return np.array([i_c if go else 0.0], dtype=np.float32)
    return pol


def oracle_min_current(cfg, s_start, s_end, i_min=5.0, margin=0.95):
    """Known-deadline reference (NOT a learned policy): idle until the solar
    window if the deadline still allows a full-current finish, then charge at
    the lowest current that meets the deadline (or the end of solar). Energy
    per SOC rises with I (I^2 R), so this minimises cost for a known
    departure. Thermal derate is applied by the caller."""
    q = cfg["pack"]["Q_pack_Ah"]
    i_max = cfg["pack"]["I_pack_max"]
    soc_t = cfg["battery"]["soc_target"]
    dt_s = float(cfg["simulation"]["dt_seconds"])
    n_steps = cfg["simulation"]["episode_steps"]

    def pol(obs, info):
        t_rem = max((n_steps - info.get("step", 0)) * dt_s / 3600.0, 1e-6)
        need = max(soc_t - info["soc"], 0.0) * q            # Ah still needed
        c = info["clock_h"]
        solar = s_start <= c < s_end
        t_to_start = (s_start - c) % 24.0
        if solar:
            avail = min(t_rem, s_end - c)
        elif t_to_start < t_rem - need / (i_max * margin):
            return np.array([0.0], dtype=np.float32)        # can still wait
        else:
            avail = t_rem
        i = float(np.clip(need / max(avail * margin, 1e-6), i_min, i_max))
        return np.array([i], dtype=np.float32)
    return pol


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def paired_boot(d, B=10000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return (np.nan, np.nan, np.nan, len(d))
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return (d.mean(), *np.percentile(bs, [2.5, 97.5]), len(d))


# ------------------------------------------------------------------ env plumbing
def _ev():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import evaluate as ev
    return ev


def make_env(ev, dt_s, steps, tier=None, soc_init=0.5):
    cfg = ev.apply_overrides(ev.load_config(ev.CONFIG_PATH), steps, soc_init,
                             tier, dt_seconds=dt_s)
    return ev.EVChargingEnv(config=cfg), cfg


def reset_ep(ev, env, hour, seed, tier, soc0):
    env._ambient_tier = tier
    env.soc_init = float(soc0)
    np.random.seed(seed)
    with ev.forced_start_hour(hour):
        obs, info = env.reset()
    info = dict(info)
    x = env._x
    # reset() info lacks thermal/voltage state -> baselines/throttle would see
    # a default 25 C on the first action. Inject the real values.
    info.update(t_core=float(x[3]), t_surface=float(x[4]),
                v_pack=float(env._last_obs_raw[3]), step=0,
                start_hour=float(hour), clock_h=float(hour) % 24.0)
    return obs, info


def run_ep(ev, env, policy, hour, seed, tier, soc0):
    obs, info = reset_ep(ev, env, hour, seed, tier, soc0)
    dt_s, tgt = env.dt_seconds, env.soc_target
    cost = cost_env = E = E_env = E_sol = t = 0.0
    peak, rate, done = -1e9, None, False
    while not done:
        a = np.asarray(policy(obs, info), dtype=np.float32).reshape(1)
        obs, _, term, trunc, info = env.step(a)
        info["start_hour"] = float(hour)
        info["clock_h"] = (float(hour) + info["step"] * dt_s / 3600.0) % 24.0
        sp, s = float(info["x_prev"][0]), float(info["soc"])
        d = dt_eff_s(info, dt_s, sp, s, rate,
                     term and not info["thermal_runaway"])
        p, tar = info["p_pack_kw"], info["tariff_rs_per_kwh"]
        e = p * d / 3600.0
        cost += e * tar
        E += e
        E_env += p * dt_s / 3600.0
        cost_env += info.get("cost_rs", p * dt_s / 3600.0 * tar)
        if info.get("solar_hour"):
            E_sol += e
        t += d
        peak = max(peak, info["t_core"])
        if not term and s > sp:
            rate = (s - sp) / dt_s
        done = term or trunc
    return dict(cost=cost, cost_env=cost_env, E=E, E_env=E_env,
                sol_frac=E_sol / E if E > 1e-9 else np.nan, t_min=t / 60.0,
                peak_C=peak - 273.15, success=float(s >= tgt),
                runaway=float(bool(info["thermal_runaway"])), soc=s,
                hour=hour, tier=tier, soc0=soc0)


def sac_base(model):
    return lambda o, i: model.predict(o, deterministic=True)[0]


def build(ev, cfg, models, a):
    """name -> factory() returning a FRESH (obs, info) policy."""
    bat = cfg["battery"]
    i_max = cfg["pack"]["I_pack_max"]
    P = {}
    sol = (ev.TariffGenerator.SOLAR_START_HOUR, ev.TariffGenerator.SOLAR_END_HOUR)
    band = (getattr(a, "derate_lo_margin", 3.0), getattr(a, "derate_hi_margin", 1.0))
    for k, m in models.items():
        b = sac_base(m)
        P[f"sac:{k}"] = lambda b=b: b
        P[f"hybrid:{k}"] = lambda b=b: throttle(b, cfg)
        # same shield, derate band set by headroom to the limit (degC)
        P[f"hybrid_hr:{k}"] = lambda b=b: throttle(b, cfg, band=band)
        # shield + deadline-aware deferral (repo's deadline_aware_deferral idea,
        # with the proportional derate and a latch)
        P[f"hybrid_defer:{k}"] = lambda b=b: throttle(b, cfg, defer=(*sol, 1.3))
    P["const_100A"] = lambda: ev.make_const_policy(100.0)
    # cc_cv_true was identical to const_200A (CV never engages, SOC 0.5-0.9);
    # the realistic charger baseline is CC with a thermal derate.
    P["cc_thermal"] = lambda: throttle(ev.make_const_policy(i_max), cfg,
                                       1.0, 1.0, False, True)
    s0, s1 = ev.TariffGenerator.SOLAR_START_HOUR, ev.TariffGenerator.SOLAR_END_HOUR
    P["oracle_min_I"] = lambda: throttle(oracle_min_current(cfg, s0, s1), cfg,
                                         1.0, 1.0, False, True)
    P["rule_based"] = lambda: ev.make_rule_based_policy(
        i_max, bat["soc_target"], bat.get("tcell_warn", bat["tcell_max"] - 5.0),
        bat["tcell_max"])
    P["delay_100A"] = lambda: delay_then_const(100.0, cfg)
    keep = getattr(a, "policies", None)
    if keep:
        keep = set(keep.split(","))
        P = {n: f for n, f in P.items() if n.split(":")[0] in keep}
    return P


def _save(df, name):
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, name)
    df.to_csv(p, index=False)
    print(f"wrote {p}")


def _fl(s):
    return [float(x) for x in s.split(",") if x.strip()]


# ------------------------------------------------------------------ 1. billing
def verify_throttle(ev, env, cfg, model, a):
    ctx = {"i_max": cfg["pack"]["I_pack_max"],
           "soc_target": cfg["battery"]["soc_target"],
           "dt_seconds": cfg["simulation"]["dt_seconds"],
           "episode_steps": cfg["simulation"]["episode_steps"],
           "pack_capacity_Ah": cfg["pack"]["Q_pack_Ah"]}
    ref = ev.HybridController(model, ctx)
    mine = throttle(sac_base(model), cfg)
    obs, info = reset_ep(ev, env, 4.0, a.seed, a.tier, a.soc_init)
    diffs, done = [], False
    while not done:
        ar = np.asarray(ref.predict(obs, info=info, deterministic=True)).reshape(-1)[0]
        am = float(mine(obs, info)[0])
        diffs.append(abs(ar - am))
        obs, _, te, tr, info = env.step(np.array([ar], dtype=np.float32))
        done = te or tr
    print(f"[verify] my throttle vs HybridController: max|dI|={max(diffs):.4f} A "
          f"over {len(diffs)} steps" +
          ("" if max(diffs) < 0.5 else
           "  -> MISMATCH: align derate/floor constants with utils/tariff_rule.py"))


def cmd_billing(a):
    import pandas as pd
    from stable_baselines3 import SAC
    ev = _ev()
    models = {"m": SAC.load(a.model)}
    rows = []
    for dt in (1.0, 60.0):
        env, cfg = make_env(ev, dt, int(a.window_h * 3600 / dt), a.tier, a.soc_init)
        try:
            P = build(ev, cfg, models, a)
            P["const_200A"] = lambda: ev.make_const_policy(200.0)
            for h in _fl(a.hours):
                for n, mk in P.items():
                    r = run_ep(ev, env, mk(), h, a.seed, a.tier, a.soc_init)
                    rows.append(dict(dt=dt, policy=n.split(":")[0], **r))
            if dt == 60.0 and a.verify:
                verify_throttle(ev, env, cfg, models["m"], a)
        finally:
            env.close()
    df = pd.DataFrame(rows)
    _save(df, "billing_check.csv")
    pd.set_option("display.width", 200)
    print(df[["dt", "hour", "policy", "cost_env", "cost", "E_env", "E", "t_min",
              "peak_C", "success"]].round(3).to_string(index=False))
    print("\nSAC - hybrid saving (Rs) and its energy part:")
    for (dt, h), g in df.groupby(["dt", "hour"]):
        s, y = g[g.policy == "sac"].iloc[0], g[g.policy == "hybrid"].iloc[0]
        print(f"dt={dt:>4.0f} h={h:>4.1f}  env-billed {s.cost_env - y.cost_env:+.2f}  "
              f"true {s.cost - y.cost:+.2f}  dE={s.E - y.E:+.3f} kWh")
    print("\nPer-policy true cost, dt=60 minus dt=1 (should be ~0 if billing is exact):")
    pv = df.pivot_table(index=["hour", "policy"], columns="dt", values="cost")
    print((pv[60.0] - pv[1.0]).round(3).to_string())


# ------------------------------------------------------------------ 2. ablation
def cmd_ablate(a):
    import pandas as pd
    from stable_baselines3 import SAC
    ev = _ev()
    model = SAC.load(a.model)
    env, cfg = make_env(ev, a.dt, int(a.window_h * 3600 / a.dt), None, a.soc_init)
    i_max = cfg["pack"]["I_pack_max"]
    grid = [10, 20, 30, 40, 60, 80, 100, 140, int(i_max)]   # was 40..200: hit the 40 A floor
    rows = []
    try:
        for tier in [int(t) for t in a.tiers.split(",")]:
            for h in _fl(a.hours):
                run = lambda pol: run_ep(ev, env, pol, h, a.seed, tier, a.soc_init)
                g = {I: run(ev.make_const_policy(float(I))) for I in grid}
                feas = [I for I in grid if g[I]["success"] and g[I]["peak_C"] <= a.peak_cap_C]
                ib = (min(feas, key=lambda I: g[I]["cost"]) if feas
                      else min(grid, key=lambda I: g[I]["peak_C"]))
                bases = {"sac": lambda: sac_base(model),
                         "const100": lambda: ev.make_const_policy(100.0),
                         "constbest": lambda I=ib: ev.make_const_policy(float(I)),
                         "const200": lambda: ev.make_const_policy(float(i_max))}
                for bn, bf in bases.items():
                    for m, f, d in itertools.product((0, 1), repeat=3):
                        pol = throttle(bf(), cfg, 1.0, 0.8 if m else 1.0, bool(f), bool(d))
                        r = run(pol)
                        rows.append(dict(base=bn, m=m, f=f, d=d, I_best=ib, **r))
                print(f"tier {tier} h={h}: best-const={ib} A", flush=True)
    finally:
        env.close()
    df = pd.DataFrame(rows)
    _save(df, "ablation_factorial.csv")
    pd.set_option("display.width", 200)
    agg = df.groupby(["base", "m", "f", "d"]).agg(
        cost=("cost", "mean"), E=("E", "mean"), peak=("peak_C", "mean"),
        t_min=("t_min", "mean"), succ=("success", "mean")).round(3)
    print(agg.to_string())
    print("\nMain effect of each factor on true cost (Rs), mean(on)-mean(off), per base:")
    for fac in ("m", "f", "d"):
        me = df.groupby(["base", fac]).cost.mean().unstack()
        print(f"  {fac}: " + "  ".join(f"{b}={me.loc[b, 1] - me.loc[b, 0]:+.2f}" for b in me.index))


# ------------------------------------------------------------------ 3. dwell
def cmd_dwell(a):
    import pandas as pd
    from stable_baselines3 import SAC
    ev = _ev()
    models = {"m": SAC.load(a.model)}
    env, cfg = make_env(ev, a.dt, int(a.window_h * 3600 / a.dt), a.tier, a.soc_init)
    rows = []
    try:
        P = build(ev, cfg, models, a)
        for h in _fl(a.hours):
            for n, mk in P.items():
                r = run_ep(ev, env, mk(), h, a.seed, a.tier, a.soc_init)
                rows.append(dict(window_h=a.window_h, policy=n.split(":")[0], **r))
    finally:
        env.close()
    df = pd.DataFrame(rows)
    _save(df, "dwell_scenarios.csv")
    pd.set_option("display.width", 200)
    print(df[["hour", "policy", "cost", "E", "sol_frac", "t_min", "peak_C", "success"]]
          .round(3).to_string(index=False))


# ------------------------------------------------------------------ 4. randomized
def _mat(df, pol, metric, ids):
    sub = df[df.policy == pol]
    ms = sorted(sub.model.unique())
    A = np.full((len(ms), len(ids)), np.nan)
    S = A.copy()
    for i, m in enumerate(ms):
        s = sub[sub.model == m].set_index("scen").reindex(ids)
        A[i], S[i] = s[metric].values, s["success"].values
    return A, S


def summarize_random(df, ids):
    print("\nSUCCESS (Wilson 95%)")
    for p, g in df.groupby("policy"):
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        print(f"  {p:<11} {k}/{n} = {k / n:.3f}  [{lo:.3f}, {hi:.3f}]")
    pairs = [("hybrid", "sac"), ("hybrid", "const_100A"), ("hybrid", "cc_thermal"),
             ("hybrid", "delay_100A"), ("hybrid", "oracle_min_I"),
             ("sac", "oracle_min_I"), ("hybrid", "rule_based"), ("sac", "const_100A"),
             ("hybrid_defer", "hybrid"), ("hybrid_defer", "oracle_min_I"),
             ("hybrid_defer", "delay_100A"), ("hybrid_hr", "hybrid")]
    print("\nPAIRED DIFFERENCE A-B, mean [95% bootstrap CI over scenarios], both-success only")
    have = set(df.policy)
    for A_, B_ in pairs:
        if A_ not in have or B_ not in have:
            continue
        for met in ("cost", "E", "peak_C", "t_min", "sol_frac"):
            a1, s1 = _mat(df, A_, met, ids)
            a2, s2 = _mat(df, B_, met, ids)
            a1, s1, a2, s2 = np.broadcast_arrays(a1, s1, a2, s2) if a1.shape[0] == a2.shape[0] \
                or 1 in (a1.shape[0], a2.shape[0]) else (a1, s1, a2, s2)
            D = np.where((s1 == 1) & (s2 == 1), a1 - a2, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = np.nanmean(D, 0)
                per_model = np.nanmean(D, 1)
            m, lo, hi, n = paired_boot(d)
            sd = f"  model-sd={per_model.std():.3f}" if len(per_model) > 1 else ""
            print(f"  {A_:>7}-{B_:<10} {met:<8} {m:+9.3f} [{lo:+9.3f},{hi:+9.3f}] n={n}{sd}")


def cmd_random(a):
    import pandas as pd
    from stable_baselines3 import SAC
    ev = _ev()
    models = {os.path.basename(p): SAC.load(p) for p in a.models.split(",")}
    rng = np.random.default_rng(a.seed)
    wins, tiers = _fl(a.windows), [int(t) for t in a.tiers.split(",")]
    lo, hi = _fl(a.soc_range)
    scen = [dict(id=i, win=float(rng.choice(wins)), tier=int(rng.choice(tiers)),
                 soc0=float(rng.uniform(lo, hi)), hour=float(rng.uniform(0, 24)),
                 seed=int(rng.integers(1 << 30))) for i in range(a.n)]
    rows = []
    for w in wins:
        env, cfg = make_env(ev, a.dt, int(w * 3600 / a.dt), None, 0.5)
        try:
            P = build(ev, cfg, models, a)
            for s in (s for s in scen if s["win"] == w):
                for n, mk in P.items():
                    r = run_ep(ev, env, mk(), s["hour"], s["seed"], s["tier"], s["soc0"])
                    fam, _, mod = n.partition(":")
                    rows.append(dict(scen=s["id"], win=w, policy=fam, model=mod or "-", **r))
                print(f"scenario {s['id'] + 1}/{a.n}", end="\r", flush=True)
        finally:
            env.close()
    df = pd.DataFrame(rows)
    _save(df, "randomized_eval.csv")
    summarize_random(df, [s["id"] for s in scen])


# ------------------------------------------------------------------ 5. bound
def cmd_bound(a):
    """Cost-vs-current curve (constant I grid) + oracle + learned/hybrid, per
    start hour, with each policy's gap to the oracle."""
    import pandas as pd
    from stable_baselines3 import SAC
    ev = _ev()
    models = {"m": SAC.load(a.model)}
    env, cfg = make_env(ev, a.dt, int(a.window_h * 3600 / a.dt), a.tier, a.soc_init)
    rows = []
    try:
        P = build(ev, cfg, models, a)
        for I in (10, 20, 30, 40, 60, 80, 100, 140, 200):
            P[f"const_{I}A"] = lambda I=I: ev.make_const_policy(float(I))
        for h in _fl(a.hours):
            for n, mk in P.items():
                r = run_ep(ev, env, mk(), h, a.seed, a.tier, a.soc_init)
                rows.append(dict(window_h=a.window_h, policy=n.split(":")[0], **r))
    finally:
        env.close()
    df = pd.DataFrame(rows)
    _save(df, "bound_oracle.csv")
    pd.set_option("display.width", 200)
    for h, g in df.groupby("hour"):
        orc = g[g.policy == "oracle_min_I"].iloc[0]
        g = g.assign(gap_Rs=g.cost - orc.cost, gap_pct=100 * (g.cost - orc.cost) / orc.cost)
        print(f"\nstart {h:g} h  (oracle cost {orc.cost:.2f} Rs, E {orc.E:.3f} kWh, "
              f"{orc.t_min:.1f} min, success {orc.success:.0f})")
        print(g[["policy", "cost", "E", "sol_frac", "t_min", "peak_C", "success",
                 "gap_Rs", "gap_pct"]].round(3).to_string(index=False))


# ------------------------------------------------------------------ 6. tight windows
def cmd_tight(a):
    """Short deadlines: the floor (I_req) only matters when the deadline binds.
    Reports deadline-met rate, not just cost."""
    import pandas as pd
    from stable_baselines3 import SAC
    ev = _ev()
    model = SAC.load(a.model)
    rows = []
    for w in _fl(a.windows):
        env, cfg = make_env(ev, a.dt, max(2, int(round(w * 3600 / a.dt))), None, a.soc_init)
        try:
            i_max = cfg["pack"]["I_pack_max"]
            arms = {"sac_raw": throttle(sac_base(model), cfg, 1.0, 1.0, False, False),
                    "sac+floor": throttle(sac_base(model), cfg, 1.0, 1.0, True, False),
                    "hybrid_full": throttle(sac_base(model), cfg, 1.0, 0.8, True, True),
                    "hybrid_nofloor": throttle(sac_base(model), cfg, 1.0, 0.8, False, True),
                    "const_100A": ev.make_const_policy(100.0),
                    "const_200A": ev.make_const_policy(float(i_max))}
            for tier in [int(t) for t in a.tiers.split(",")]:
                for h in _fl(a.hours):
                    for n, pol in arms.items():
                        r = run_ep(ev, env, pol, h, a.seed, tier, a.soc_init)
                        rows.append(dict(window_h=w, policy=n, **r))
        finally:
            env.close()
        print(f"window {w} h done", flush=True)
    df = pd.DataFrame(rows)
    _save(df, "tight_windows.csv")
    pd.set_option("display.width", 200)
    print(df.groupby(["window_h", "policy"]).agg(
        met=("success", "mean"), cost=("cost", "mean"), peak=("peak_C", "mean"),
        t_min=("t_min", "mean")).round(3).to_string())


# ------------------------------------------------------------------ 7. hard safety cases
def cmd_safety(a):
    """Ambient above the training tiers; low soc_init. Cell starts equilibrated
    to the override ambient (env behaviour when a tier is set)."""
    import pandas as pd
    from stable_baselines3 import SAC
    ev = _ev()
    models = {"m": SAC.load(a.model)}
    if not a.policies:   # idlers (oracle/delay) are slow and not safety-relevant
        a.policies = "sac,hybrid,hybrid_hr,hybrid_defer,rule_based,cc_thermal,const_100A"
    env, cfg = make_env(ev, a.dt, int(a.window_h * 3600 / a.dt), 43, 0.5)
    rng = np.random.default_rng(a.seed)
    rows = []
    try:
        P = build(ev, cfg, models, a)
        P["const_200A"] = lambda: ev.make_const_policy(200.0)
        for amb in _fl(a.ambients):
            T = float(amb) + 273.15
            env._get_tambient_profile = (lambda T=T: np.full(env.episode_steps, T, np.float32))
            for soc0 in _fl(a.socs):
                for k in range(a.n):
                    h, sd = float(rng.uniform(0, 24)), int(rng.integers(1 << 30))
                    for n, mk in P.items():
                        r = run_ep(ev, env, mk(), h, sd, 43, soc0)
                        rows.append(dict(amb_C=amb, soc_init=soc0, policy=n.split(":")[0], ep=k, **r))
                print(f"ambient {amb} soc0 {soc0} done", flush=True)
    finally:
        env.close()
    df = pd.DataFrame(rows)
    _save(df, "safety_cases.csv")
    print("\nrunaway / success (Wilson 95%) and peak core T")
    for (amb, s0, p), g in df.groupby(["amb_C", "soc_init", "policy"]):
        n, kr, ks = len(g), int(g.runaway.sum()), int(g.success.sum())
        rl, rh = wilson(kr, n)
        print(f"  amb {amb:>4g} soc0 {s0:>4g} {p:<12} runaway {kr}/{n} [{rl:.2f},{rh:.2f}]  "
              f"success {ks}/{n}  peak mean {g.peak_C.mean():.1f} max {g.peak_C.max():.1f}")


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model")
        p.add_argument("--tier", type=int, default=43)
        p.add_argument("--soc-init", type=float, default=0.5)
        p.add_argument("--seed", type=int, default=12345)
        p.add_argument("--dt", type=float, default=60.0)
        p.add_argument("--window-h", type=float, default=8.0)
        p.add_argument("--hours", default="4,12")
        p.add_argument("--v-cv", type=float, default=385.0,
                       help="CV setpoint [V]; keep below the plant clamp (~386.9)")
        p.add_argument("--kp", type=float, default=5.0)
        p.add_argument("--policies", default=None,
                       help="comma-separated policy families to keep, e.g. "
                            "sac,hybrid,hybrid_hr,hybrid_defer,rule_based")
        p.add_argument("--derate-lo-margin", type=float, default=3.0,
                       help="hybrid_hr: full current below T_lim minus this [degC]")
        p.add_argument("--derate-hi-margin", type=float, default=1.0,
                       help="hybrid_hr: zero current at T_lim minus this [degC]")

    p = sub.add_parser("billing"); common(p); p.add_argument("--verify", action="store_true")
    p.set_defaults(f=cmd_billing)
    p = sub.add_parser("ablate"); common(p)
    p.add_argument("--tiers", default="4,24,43")
    p.add_argument("--peak-cap-C", type=float, default=45.9)
    p.set_defaults(f=cmd_ablate)
    p = sub.add_parser("dwell"); common(p)
    p.set_defaults(f=cmd_dwell, hours="6,7,8,14,15", window_h=4.0)
    p = sub.add_parser("random"); common(p)
    p.add_argument("--models", required=True, help="comma-separated model paths (training seeds)")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--windows", default="2,8")
    p.add_argument("--tiers", default="4,24,43")
    p.add_argument("--soc-range", default="0.1,0.6")
    p.set_defaults(f=cmd_random)
    p = sub.add_parser("bound"); common(p)
    p.set_defaults(f=cmd_bound, hours="4,8", window_h=4.0)
    p = sub.add_parser("tight"); common(p)
    p.add_argument("--windows", default="0.3,0.35,0.4,0.5,0.75")
    p.add_argument("--tiers", default="24,43")
    p.set_defaults(f=cmd_tight, hours="4,12")
    p = sub.add_parser("safety"); common(p)
    p.add_argument("--ambients", default="43,45,48")
    p.add_argument("--socs", default="0.1,0.3")
    p.add_argument("--n", type=int, default=10)
    p.set_defaults(f=cmd_safety, window_h=2.0)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()