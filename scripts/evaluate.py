# =============================================================
# evaluate.py -- Evaluate a trained SAC policy against credible baselines
# on the EVCS-DRL env, with fair (equal-success + Pareto) comparison.
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================
#
# BASELINES (increasing strength -- a fair comparison needs the strong ones)
#   const_100/200A : naive fixed current (can't adapt to anything).
#   cc_cv          : industry-standard CC-CV. Max current until V/T threshold,
#                    then taper. What real chargers do; the expected baseline.
#   rule_based     : hand-written thermal/tariff heuristic (back off near the
#                    limit, prefer solar hours given slack). Beating it = real.
#
# FAIR COMPARISON (both reported)
#   EQUAL-SUCCESS: among policies that reach soc_target, who did it cheaper/
#                  cooler/healthier. (Comparing a winner to a non-finisher is
#                  meaningless -- filtered out.)
#   PARETO: in (cost, peak_temp) space among successful runs, which policies
#           are not dominated. Claim = "DRL on the frontier", not "wins all axes".
#
# NEW: --save-traj  saves one representative episode per policy as a CSV
#      with step-level: time_of_day_hr, i_pack_A, soc, t_core_C,
#      t_surface_C, tariff_rs_kwh, p_pack_kw -- for the current vs ToD plot.
#
# Run the SAME task you trained on (config episode_steps/soc_init/ambient_tier).

import argparse
import contextlib
import csv
import os
import sys
import copy
import yaml
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root (this file now lives in scripts/)
for _sub in ("env", "utils", "policies"):
    _p = os.path.join(ROOT_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evcs_env import EVChargingEnv          # noqa: E402
from tariff_generator import TariffGenerator  # noqa: E402
from hybrid_controller import HybridController  # noqa: E402

CONFIG_PATH = os.path.join(ROOT_DIR, "config", "env_config.yaml")


# ----------------------------------------------------------
# MATCHED-CASE SUPPORT
# ----------------------------------------------------------
# EVChargingEnv.reset() always calls TariffGenerator.random_start_hour(),
# which spins up its own unseeded np.random.default_rng() per call -- it
# does NOT respect np.random.seed(). So there is currently no way to force
# a specific start_hour from outside the env. Rather than edit evcs_env.py /
# tariff_generator.py (out of scope for this diagnostic), we temporarily
# monkeypatch the staticmethod for the duration of a matched-case run and
# restore it afterwards. This makes every policy see the IDENTICAL tariff/
# ambient-timing scenario without touching the physics/env/reward source.
@contextlib.contextmanager
def forced_start_hour(hour: float):
    original = TariffGenerator.random_start_hour
    TariffGenerator.random_start_hour = staticmethod(lambda rng=None: float(hour))
    try:
        yield
    finally:
        TariffGenerator.random_start_hour = original


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_overrides(cfg, episode_steps, soc_init, ambient_tier, dt_seconds=None):
    cfg = copy.deepcopy(cfg)
    if episode_steps is not None:
        cfg["simulation"]["episode_steps"] = episode_steps
    if soc_init is not None:
        cfg["battery"]["soc_init"] = soc_init
    if ambient_tier is not None:
        cfg["simulation"]["ambient_tier"] = ambient_tier
    if dt_seconds is not None:
        # Long-horizon mode: wall-clock seconds per control step. e.g.
        # dt_seconds=60, episode_steps=480 -> an 8h plug-in window, while
        # evcs_env.py still sub-steps the frozen .m physics at 1s internally
        # (see config/env_config.yaml simulation.physics_dt_seconds).
        cfg["simulation"]["dt_seconds"] = dt_seconds
    return cfg


# ---- policies: map (obs, last_info) -> pack-current action ----
def make_const_policy(amp):
    def pol(obs, info):
        return np.array([amp], dtype=np.float32)
    return pol


def make_cc_cv_policy(i_max, v_pack_taper, t_core_taper_K):
    def pol(obs, info):
        i = i_max
        if info.get("v_pack", 0.0) >= v_pack_taper:
            i = i_max * 0.3
        if info.get("t_core", 0.0) >= t_core_taper_K:
            i = min(i, i_max * 0.25)
        return np.array([max(i, 0.0)], dtype=np.float32)
    return pol


def make_rule_based_policy(i_max, soc_target, t_warn_K, t_limit_K, cheap_pref=True):
    def pol(obs, info):
        t_core = info.get("t_core", 0.0)
        soc = info.get("soc", 0.0)
        solar = info.get("solar_hour", False)
        i = i_max
        if t_core >= t_warn_K:
            frac = (t_limit_K - t_core) / max(t_limit_K - t_warn_K, 1e-6)
            i = i_max * max(min(frac, 1.0), 0.1)
        if cheap_pref and (not solar) and soc < (soc_target - 0.15):
            i = min(i, i_max * 0.5)
        return np.array([max(i, 0.0)], dtype=np.float32)
    return pol


def make_delay_to_solar_policy(i_max):
    """BANG-BANG SOLAR-SHIFTING REFERENCE, not a deployable baseline (and
    not an "oracle" -- it's a simple two-state rule, not a solver for the
    true cost-optimal policy, so it should not be read as an upper bound):
    hold ~0A until solar_hour is True, then charge at full current. Used
    only to quantify the BEST-CASE tariff headroom a long-horizon episode
    offers (Phase 2 feasibility check) -- i.e. "what would charging-in-
    solar cost vs charging-now", not a controller we'd ever ship (it
    ignores thermal/SOC margin)."""
    def pol(obs, info):
        solar = info.get("solar_hour", False)
        return np.array([i_max if solar else 0.0], dtype=np.float32)
    return pol


def run_episode(env, policy, soc_target, collect_traj=False,
                dt_h=None, tcell_max_K=None):
    """dt_h / tcell_max_K are optional (default None -> the new tariff-
    awareness fields below come back as NaN). Passing them in additionally
    populates: energy_kwh, solar/nonsolar_energy_kwh, pct_energy_cheap,
    avg_i_cheap, avg_i_expensive, avg_i_overall, min_thermal_margin_C.
    All pre-existing keys/behaviour are unchanged."""
    obs, info = env.reset()
    start_hour = info.get("start_hour", 0.0)
    done = False
    total_r = 0.0
    cost = solar_cost = nonsolar_cost = 0.0
    energy_kwh = solar_energy_kwh = nonsolar_energy_kwh = 0.0
    cheap_i_sum = cheap_i_n = expensive_i_sum = expensive_i_n = 0.0
    peak_tcore = -np.inf
    min_thermal_margin_K = np.inf
    steps = 0
    last_info = dict(info)
    last_info.setdefault("v_pack", 0.0)
    last_info.setdefault("t_core", env.tcore_init)
    traj = [] if collect_traj else None

    while not done:
        action = policy(obs, last_info)
        obs, r, term, trunc, info = env.step(action)
        total_r += r
        cost += info.get("cost_rs", 0.0)
        p_pack_kw = info.get("p_pack_kw", 0.0)
        i_pack = info.get("i_pack_actual", 0.0)
        e_kwh = (p_pack_kw * dt_h) if dt_h is not None else 0.0
        energy_kwh += e_kwh
        if info.get("solar_hour"):
            solar_cost += info.get("cost_rs", 0.0)
            solar_energy_kwh += e_kwh
            cheap_i_sum += i_pack; cheap_i_n += 1
        else:
            nonsolar_cost += info.get("cost_rs", 0.0)
            nonsolar_energy_kwh += e_kwh
            expensive_i_sum += i_pack; expensive_i_n += 1
        t_core = info.get("t_core", -np.inf)
        peak_tcore = max(peak_tcore, t_core)
        if tcell_max_K is not None:
            min_thermal_margin_K = min(min_thermal_margin_K, tcell_max_K - t_core)
        steps += 1
        last_info = info
        done = term or trunc

        if collect_traj:
            # dt_h is hours-per-step; fall back to the old 1s/step assumption
            # if not provided (preserves prior behaviour for any other caller).
            step_hours = dt_h if dt_h is not None else (1.0 / 3600.0)
            tod_hr = (start_hour + steps * step_hours) % 24.0
            traj.append({
                "step":           steps,
                "time_of_day_hr": round(tod_hr, 5),
                "i_pack_A":       round(info.get("i_pack_actual", float("nan")), 3),
                "soc":            round(info.get("soc", float("nan")), 5),
                "t_core_C":       round(info.get("t_core", float("nan")) - 273.15, 3),
                "t_surface_C":    round(info.get("t_surface", float("nan")) - 273.15, 3),
                "tariff_rs_kwh":  round(info.get("tariff_rs_per_kwh", float("nan")), 3),
                "p_pack_kw":      round(info.get("p_pack_kw", float("nan")), 3),
                "cost_rs_step":   round(info.get("cost_rs", float("nan")), 5),
            })

    fs = last_info.get("soc", float("nan"))
    total_i_n = cheap_i_n + expensive_i_n
    result = {
        "reward": total_r, "final_soc": fs,
        "success": 1.0 if fs >= soc_target else 0.0,
        "length": steps, "cost_rs": cost,
        "solar_cost": solar_cost, "nonsolar_cost": nonsolar_cost,
        "peak_tcore_C": peak_tcore - 273.15,
        "runaway": 1.0 if last_info.get("thermal_runaway") else 0.0,
        "soh_end": last_info.get("soh", float("nan")),
        "start_hour": start_hour,
        # ---- additive tariff-awareness metrics ----
        "energy_kwh": energy_kwh,
        "solar_energy_kwh": solar_energy_kwh,
        "nonsolar_energy_kwh": nonsolar_energy_kwh,
        "pct_energy_cheap": (solar_energy_kwh / energy_kwh * 100.0)
                             if energy_kwh > 1e-9 else float("nan"),
        "avg_i_cheap": (cheap_i_sum / cheap_i_n) if cheap_i_n > 0 else float("nan"),
        "avg_i_expensive": (expensive_i_sum / expensive_i_n)
                            if expensive_i_n > 0 else float("nan"),
        "avg_i_overall": ((cheap_i_sum + expensive_i_sum) / total_i_n)
                          if total_i_n > 0 else float("nan"),
        "min_thermal_margin_C": min_thermal_margin_K
                                 if (tcell_max_K is not None and np.isfinite(min_thermal_margin_K))
                                 else float("nan"),
    }
    if collect_traj:
        result["traj"] = traj
    return result


def _avg_rows(rows):
    """Mean of numeric fields across repeats of the same matched case."""
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


# ----------------------------------------------------------
# PHASE 2: LONG-HORIZON TARIFF-HEADROOM FEASIBILITY CHECK
# ----------------------------------------------------------
# No policy/learning needed here -- this answers a narrower question than
# the matched-case diagnostic below: "if a controller perfectly delayed
# charging into the solar window, how much would that actually save vs
# charging the instant the plug goes in?" Runs charge_immediately
# (const_200A: fastest possible "now") and the bang-bang delay_to_solar
# reference policy on the IDENTICAL forced start_hour/horizon, and reports
# the cost gap.
def quantify_tariff_headroom(env, soc_target, i_max, dt_h, tcell_max_K,
                              start_hour, seed):
    print("\n" + "#" * 108)
    print(f"# TARIFF-HEADROOM FEASIBILITY CHECK -- start_hour={start_hour:.0f}:00, "
          f"episode_steps={env.episode_steps}, dt_seconds={env.dt_seconds}, "
          f"horizon={env.episode_steps * env.dt_seconds / 3600.0:.1f}h")
    print("#" * 108)

    probes = {
        "charge_immediately": make_const_policy(i_max),
        "delay_to_solar (bang-bang ref)": make_delay_to_solar_policy(i_max),
    }
    rows = {}
    with forced_start_hour(start_hour):
        for name, pol in probes.items():
            np.random.seed(seed)
            rows[name] = run_episode(env, pol, soc_target, dt_h=dt_h, tcell_max_K=tcell_max_K)

    print(f"\n{'policy':<24}{'succ':>6}{'finalSOC':>10}{'len(steps)':>11}"
          f"{'time(h)':>9}{'cost(Rs)':>10}{'%cheap-E':>10}")
    for name, r in rows.items():
        print(f"{name:<24}{'Y' if r['success'] >= 1.0 else 'N':>6}{r['final_soc']:>10.3f}"
              f"{r['length']:>11.0f}{r['length'] * dt_h:>9.2f}{r['cost_rs']:>10.2f}"
              f"{r['pct_energy_cheap']:>10.1f}")

    immediate = rows["charge_immediately"]
    delayed = rows["delay_to_solar (bang-bang ref)"]
    saving_rs = immediate["cost_rs"] - delayed["cost_rs"]
    saving_pct = (saving_rs / immediate["cost_rs"] * 100.0) if immediate["cost_rs"] > 1e-9 else float("nan")

    print(f"\ncharge_immediately took {immediate['length']:.0f} steps "
          f"({immediate['length']*dt_h:.2f}h of the {env.episode_steps*env.dt_seconds/3600.0:.1f}h "
          f"window) to reach target -- i.e. the charge completes in "
          f"{'WELL UNDER' if immediate['length'] < 0.5*env.episode_steps else 'most of'} "
          f"the available time.")
    print(f"delay_to_solar (bang-bang ref) took {delayed['length']:.0f} steps "
          f"({delayed['length']*dt_h:.2f}h) and spent "
          f"{delayed['pct_energy_cheap']:.1f}% of its energy in the cheap window "
          f"(vs {immediate['pct_energy_cheap']:.1f}% for charging immediately).")
    print(f"\nPOTENTIAL SAVING (charge-immediately cost minus charge-in-solar cost) = "
          f"Rs {saving_rs:+.2f}  ({saving_pct:+.1f}% of the immediate-charge cost)")
    if not (immediate["success"] >= 1.0):
        print("WARNING: charge_immediately did not reach soc_target within the horizon -- "
              "increase episode_steps or check soc_init/i_max.")
    if not (delayed["success"] >= 1.0):
        print("WARNING: delay_to_solar (bang-bang ref) did not reach soc_target within the horizon -- "
              "solar window may not be reachable from this start_hour at this horizon length.")
    return rows, saving_rs, saving_pct


def agg(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def summarize(name, rows):
    print(f"\n=== {name}  (n={len(rows)}) ===")
    print(f"  success rate   : {agg(rows,'success').mean()*100:5.1f}%")
    print(f"  final SOC      : {agg(rows,'final_soc').mean():.3f}")
    print(f"  episode length : {agg(rows,'length').mean():7.1f}")
    print(f"  energy cost    : Rs {agg(rows,'cost_rs').mean():7.2f}")
    print(f"  peak core T    : {agg(rows,'peak_tcore_C').mean():5.1f} C "
          f"(max {agg(rows,'peak_tcore_C').max():.1f})")
    print(f"  runaway rate   : {agg(rows,'runaway').mean()*100:5.1f}%")
    print(f"  SOH at end     : {agg(rows,'soh_end').mean():.5f}")
    print(f"  mean reward    : {agg(rows,'reward').mean():8.2f}")


def equal_success_table(all_rows):
    print("\n" + "=" * 64)
    print("EQUAL-SUCCESS COMPARISON (successful episodes only)")
    print("=" * 64)
    print(f"{'policy':<14}{'succ%':>7}{'cost(Rs)':>10}{'peakT(C)':>10}{'len':>7}{'SOH':>9}")
    for name, rows in all_rows.items():
        succ = [r for r in rows if r["success"] >= 1.0]
        sr = len(succ) / len(rows) * 100
        if succ:
            cost = np.mean([r["cost_rs"] for r in succ])
            pk = np.mean([r["peak_tcore_C"] for r in succ])
            ln = np.mean([r["length"] for r in succ])
            soh = np.mean([r["soh_end"] for r in succ])
            print(f"{name:<14}{sr:>6.0f}%{cost:>10.2f}{pk:>10.1f}{ln:>7.0f}{soh:>9.5f}")
        else:
            print(f"{name:<14}{sr:>6.0f}%{'--':>10}{'--':>10}{'--':>7}{'--':>9}  (never succeeded)")


def pareto_table(all_rows):
    print("\n" + "=" * 64)
    print("PARETO ANALYSIS (cost vs peak-temp, successful runs; lower=better)")
    print("=" * 64)
    pts = []
    for name, rows in all_rows.items():
        succ = [r for r in rows if r["success"] >= 1.0]
        if not succ:
            continue
        pts.append((name,
                    np.mean([r["cost_rs"] for r in succ]),
                    np.mean([r["peak_tcore_C"] for r in succ])))
    print(f"{'policy':<14}{'cost(Rs)':>10}{'peakT(C)':>10}{'frontier?':>16}")
    for name, c, p in pts:
        dominated = any((c2 <= c and p2 <= p and (c2 < c or p2 < p))
                        for n2, c2, p2 in pts if n2 != name)
        print(f"{name:<14}{c:>10.2f}{p:>10.1f}{('DOMINATED' if dominated else 'PARETO-OPTIMAL'):>16}")
    print("\nPaper claim: PARETO-OPTIMAL policies are not beaten on BOTH cost and\n"
          "temperature by any other. DRL on the frontier + a baseline DOMINATED\n"
          "= that baseline is strictly worse. That is the defensible result.")


# ----------------------------------------------------------
# WORKFLOW TRACE (--trace): one CSV row per env.step() for a single policy/
# start_hour, with the full state/observation/cost pipeline visible -- for
# plot_workflow.py. Reads the read-only diagnostic fields evcs_env.py's
# step() now exposes in info (x_prev/x_next/obs_cell_raw/pack_obs_raw/
# rl_obs_raw/t_ambient); does not call anything beyond env.reset()/env.step(),
# so physics/reward/training are untouched.
# ----------------------------------------------------------
TRACE_FIELDS = [
    "episode", "step", "time_s", "time_hr", "start_hour", "clock_hour",
    "policy", "ambient_tier",
    "action_I_pack_cmd",
    "xprev_SOC", "xprev_V1", "xprev_V2", "xprev_Tcore_K", "xprev_Tsurface_K", "xprev_Qfade",
    "xnext_SOC", "xnext_V1", "xnext_V2", "xnext_Tcore_K", "xnext_Tsurface_K", "xnext_Qfade",
    "obs_cell_SOC", "obs_cell_Tcore_K", "obs_cell_Tsurface_K", "obs_cell_Vcell", "obs_cell_Icell",
    "obs_cell_Rinternal", "obs_cell_Qgen", "obs_cell_Qfade", "obs_cell_SOH",
    "pack_obs_Vpack", "pack_obs_Ppack_kW", "pack_obs_Ipack_actual", "pack_obs_SOC",
    "rl_obs_SOC", "rl_obs_Tcore_K", "rl_obs_Tsurface_K", "rl_obs_Vpack", "rl_obs_Ipack",
    "rl_obs_Rinternal", "rl_obs_Qgen", "rl_obs_Qfade", "rl_obs_SOH", "rl_obs_Tambient_K", "rl_obs_tariff",
    "Tcore_C", "Tsurface_C", "Tambient_C",
    "tariff_rs_per_kwh", "step_energy_kwh", "step_cost_rs", "cumulative_cost_rs",
    "reward", "done", "success",
]


def run_episode_trace(env, policy, policy_name, soc_target, ambient_tier, episode_num=1):
    """Run ONE episode, returning one dict per control step with the full
    x_prev/x_next/obs_cell/pack_obs/rl_obs/cost pipeline (TRACE_FIELDS)."""
    obs, info = env.reset()
    start_hour = float(info.get("start_hour", 0.0))
    dt_seconds = env.dt_seconds
    dt_hr = dt_seconds / 3600.0
    cumulative_cost_rs = 0.0
    rows = []
    done = False
    while not done:
        action = policy(obs, info)
        action_cmd = float(np.asarray(action).reshape(-1)[0])
        obs, reward, term, trunc, info = env.step(action)
        done = bool(term or trunc)

        step = info["step"]
        x_prev = info["x_prev"]
        x_next = info["x_next"]
        obs_cell = info["obs_cell_raw"]
        pack_obs = info["pack_obs_raw"]
        rl_obs = info["rl_obs_raw"]
        t_amb_K = float(info["t_ambient"])
        tariff = float(info["tariff_rs_per_kwh"])

        time_s = step * dt_seconds
        time_hr = time_s / 3600.0
        clock_hour = (start_hour + time_hr) % 24.0

        step_energy_kwh = float(pack_obs[1]) * dt_hr
        step_cost_rs = step_energy_kwh * tariff
        cumulative_cost_rs += step_cost_rs

        rows.append({
            "episode": episode_num, "step": step,
            "time_s": time_s, "time_hr": time_hr,
            "start_hour": start_hour, "clock_hour": clock_hour,
            "policy": policy_name, "ambient_tier": ambient_tier,
            "action_I_pack_cmd": action_cmd,
            "xprev_SOC": float(x_prev[0]), "xprev_V1": float(x_prev[1]),
            "xprev_V2": float(x_prev[2]), "xprev_Tcore_K": float(x_prev[3]),
            "xprev_Tsurface_K": float(x_prev[4]), "xprev_Qfade": float(x_prev[5]),
            "xnext_SOC": float(x_next[0]), "xnext_V1": float(x_next[1]),
            "xnext_V2": float(x_next[2]), "xnext_Tcore_K": float(x_next[3]),
            "xnext_Tsurface_K": float(x_next[4]), "xnext_Qfade": float(x_next[5]),
            "obs_cell_SOC": float(obs_cell[0]), "obs_cell_Tcore_K": float(obs_cell[1]),
            "obs_cell_Tsurface_K": float(obs_cell[2]), "obs_cell_Vcell": float(obs_cell[3]),
            "obs_cell_Icell": float(obs_cell[4]), "obs_cell_Rinternal": float(obs_cell[5]),
            "obs_cell_Qgen": float(obs_cell[6]), "obs_cell_Qfade": float(obs_cell[7]),
            "obs_cell_SOH": float(obs_cell[8]),
            "pack_obs_Vpack": float(pack_obs[0]), "pack_obs_Ppack_kW": float(pack_obs[1]),
            "pack_obs_Ipack_actual": float(pack_obs[2]), "pack_obs_SOC": float(pack_obs[3]),
            "rl_obs_SOC": float(rl_obs[0]), "rl_obs_Tcore_K": float(rl_obs[1]),
            "rl_obs_Tsurface_K": float(rl_obs[2]), "rl_obs_Vpack": float(rl_obs[3]),
            "rl_obs_Ipack": float(rl_obs[4]), "rl_obs_Rinternal": float(rl_obs[5]),
            "rl_obs_Qgen": float(rl_obs[6]), "rl_obs_Qfade": float(rl_obs[7]),
            "rl_obs_SOH": float(rl_obs[8]), "rl_obs_Tambient_K": float(rl_obs[9]),
            "rl_obs_tariff": float(rl_obs[10]),
            "Tcore_C": float(obs_cell[1]) - 273.15, "Tsurface_C": float(obs_cell[2]) - 273.15,
            "Tambient_C": t_amb_K - 273.15,
            "tariff_rs_per_kwh": tariff, "step_energy_kwh": step_energy_kwh,
            "step_cost_rs": step_cost_rs, "cumulative_cost_rs": cumulative_cost_rs,
            "reward": float(reward), "done": done,
            "success": bool(float(obs_cell[0]) >= soc_target),
        })
    return rows


def save_workflow_trace(rows, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
        w.writeheader()
        w.writerows(rows)


def save_trajectories(all_traj_rows, out_dir):
    """Save one representative (first successful, or first) episode per policy as CSV."""
    os.makedirs(out_dir, exist_ok=True)
    traj_fields = ["step", "time_of_day_hr", "i_pack_A", "soc",
                   "t_core_C", "t_surface_C", "tariff_rs_kwh",
                   "p_pack_kw", "cost_rs_step"]
    saved = []
    for name, rows in all_traj_rows.items():
        # pick first successful episode, else first episode
        rep = next((r for r in rows if r["success"] >= 1.0), rows[0])
        traj = rep.get("traj", [])
        if not traj:
            continue
        fname = os.path.join(out_dir, f"traj_{name}.csv")
        with open(fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=traj_fields)
            w.writeheader()
            w.writerows(traj)
        saved.append(fname)
        print(f"  wrote {fname}  ({len(traj)} steps, start_hour={rep['start_hour']:.2f}h)")
    return saved


# ----------------------------------------------------------
# MATCHED-CASE TARIFF-AWARENESS DIAGNOSTIC
# ----------------------------------------------------------
# Every policy is run on the SAME start_hour (forced via forced_start_hour),
# the SAME cfg/env (soc_init, soc_target, ambient_tier, episode_steps already
# shared across all policies in main()), and the SAME seed. With ambient_tier
# forced and only one NASA battery loaded per tier, the resulting episode is
# fully deterministic for any deterministic policy, so `repeats` defaults to
# 1; it exists for robustness if more NASA batteries get added to a tier later.
def run_matched_cases(env, policies, soc_target, start_hours, dt_h, tcell_max_K,
                       seed, repeats=1, collect_traj=False):
    cases = {}
    for hour in start_hours:
        with forced_start_hour(hour):
            case_rows = {}
            for name, pol in policies.items():
                np.random.seed(seed)
                rows = [run_episode(env, pol, soc_target, collect_traj=collect_traj,
                                     dt_h=dt_h, tcell_max_K=tcell_max_K)
                        for _ in range(repeats)]
                case_rows[name] = rows
            cases[hour] = case_rows
    return cases


def _case_row(cases, hour, name):
    rows = cases[hour][name]
    return rows[0] if len(rows) == 1 else _avg_rows(rows)


def matched_case_table(start_hour, case_rows):
    solar = TariffGenerator.is_solar_hour(start_hour)
    print("\n" + "=" * 108)
    print(f"MATCHED CASE: start_hour={start_hour:.0f}:00  "
          f"({'ENTIRELY within solar window (cheap)' if solar else 'ENTIRELY outside solar window (expensive)'} "
          f"-- episode too short to cross the 09:00/16:00 boundary)")
    print("=" * 108)
    print(f"{'policy':<12}{'succ%':>7}{'finalSOC':>10}{'len':>6}{'cost(Rs)':>10}"
          f"{'%cheap-E':>10}{'I_cheap':>9}{'I_exp':>9}{'E(kWh)':>9}"
          f"{'minMargin(C)':>13}{'peakT(C)':>9}{'SOH':>10}")
    for name, rows in case_rows.items():
        r = rows[0] if len(rows) == 1 else _avg_rows(rows)
        print(f"{name:<12}{r['success']*100:>6.0f}%{r['final_soc']:>10.3f}"
              f"{r['length']:>6.0f}{r['cost_rs']:>10.2f}"
              f"{r['pct_energy_cheap']:>10.1f}{r['avg_i_cheap']:>9.1f}"
              f"{r['avg_i_expensive']:>9.1f}{r['energy_kwh']:>9.2f}"
              f"{r['min_thermal_margin_C']:>13.1f}{r['peak_tcore_C']:>9.1f}"
              f"{r['soh_end']:>10.5f}")


def tariff_awareness_summary(cases, start_hours):
    policy_names = list(next(iter(cases.values())).keys())

    print("\n" + "=" * 108)
    print("TARIFF-AWARENESS SIGNAL 1: % of charging energy delivered in cheap (solar) hours, per case")
    print("=" * 108)
    print(f"{'policy':<12}" + "".join(f"{'h='+str(int(h))+'h':>10}" for h in start_hours)
          + f"{'spread(pp)':>12}")
    pct_by_policy = {}
    for name in policy_names:
        vals = [_case_row(cases, h, name)["pct_energy_cheap"] for h in start_hours]
        pct_by_policy[name] = vals
        spread = np.nanmax(vals) - np.nanmin(vals)
        print(f"{name:<12}" + "".join(f"{v:>10.1f}" for v in vals) + f"{spread:>12.1f}")
    print("\nNOTE: at episode_steps as short as this (~20 min for 1200 steps), the KSERC")
    print("solar window (09:00-16:00) cannot transition mid-episode for any of these start")
    print("hours -- each case is ENTIRELY solar (h in solar window) or ENTIRELY non-solar.")
    print("So this column is expected to read ~100%/~0%, NOT a graded value: there is no")
    print("within-episode 'wait for solar' opportunity at this horizon. The real tariff-")
    print("awareness signal at this horizon is whether CHARGING AGGRESSION differs between")
    print("cheap-regime episodes and expensive-regime episodes (signal 2, below).")

    cheap_hours = [h for h in start_hours if TariffGenerator.is_solar_hour(h)]
    expensive_hours = [h for h in start_hours if not TariffGenerator.is_solar_hour(h)]
    print("\n" + "=" * 108)
    print("TARIFF-AWARENESS SIGNAL 2: charging aggression, cheap-regime vs expensive-regime EPISODES")
    print(f"  cheap-regime start hours={cheap_hours}   expensive-regime start hours={expensive_hours}")
    print("=" * 108)
    print(f"{'policy':<12}{'I@cheap-h':>11}{'I@exp-h':>10}{'diffI(A)':>10}"
          f"{'E@cheap-h(kWh)':>16}{'E@exp-h(kWh)':>14}")
    summary = {}
    for name in policy_names:
        i_cheap = float(np.nanmean([_case_row(cases, h, name)["avg_i_overall"] for h in cheap_hours])) \
            if cheap_hours else float("nan")
        i_exp = float(np.nanmean([_case_row(cases, h, name)["avg_i_overall"] for h in expensive_hours])) \
            if expensive_hours else float("nan")
        e_cheap = float(np.nanmean([_case_row(cases, h, name)["energy_kwh"] for h in cheap_hours])) \
            if cheap_hours else float("nan")
        e_exp = float(np.nanmean([_case_row(cases, h, name)["energy_kwh"] for h in expensive_hours])) \
            if expensive_hours else float("nan")
        summary[name] = dict(i_cheap=i_cheap, i_exp=i_exp, e_cheap=e_cheap, e_exp=e_exp)
        print(f"{name:<12}{i_cheap:>11.1f}{i_exp:>10.1f}{(i_cheap - i_exp):>10.1f}"
              f"{e_cheap:>16.2f}{e_exp:>14.2f}")

    print("\n" + "-" * 108)
    learned = summary.get("learned")
    base = summary.get("const_100A")
    if learned and base:
        learned_pct_mean = float(np.nanmean(pct_by_policy.get("learned", [float("nan")])))
        base_pct_mean = float(np.nanmean(pct_by_policy.get("const_100A", [float("nan")])))
        learned_gap = learned["i_cheap"] - learned["i_exp"]
        base_gap = base["i_cheap"] - base["i_exp"]
        print(f"learned mean %cheap-energy (signal 1) = {learned_pct_mean:.1f}%   "
              f"const_100A = {base_pct_mean:.1f}%   diff = {learned_pct_mean - base_pct_mean:+.1f}pp")
        print(f"learned current gap, cheap-episodes minus expensive-episodes (signal 2) = {learned_gap:+.1f} A")
        print(f"const_100A current gap (same)                                          = {base_gap:+.1f} A")
        modulates_more = abs(learned_gap) > abs(base_gap) + 1.0
        print(f"\nDIRECT ANSWER -- does the Stage B SAC policy charge a higher fraction of energy in")
        print(f"cheap solar hours than const_100A?  -->  "
              f"{'YES' if learned_pct_mean > base_pct_mean + 1.0 else 'NO / NOT MEASURABLY (signal 1 is saturated 100/0 by construction -- see signal 2)'}")
        print(f"DIRECT ANSWER -- does the learned policy modulate CURRENT between cheap- and")
        print(f"expensive-regime episodes more than the naive const_100A baseline?  -->  "
              f"{'YES' if modulates_more else 'NO -- const_100A (which cannot modulate at all) shows a similar or larger spread'}")

    print("\n" + "-" * 108)
    print("Does behaviour change across the 4 start hours at all (i.e. does start_hour matter")
    print(f"within this {'' if not start_hours else ''}episode horizon)?")
    for name in policy_names:
        vals = pct_by_policy[name]
        spread = np.nanmax(vals) - np.nanmin(vals)
        moves = "YES (varies)" if spread > 2.0 else "NO (flat across all 4 hours)"
        print(f"  {name:<12}: %cheap-energy spread across hours = {spread:5.1f}pp  -> {moves}")


def plot_matched_trajectories(cases, start_hours, out_dir, policy_name="learned"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for h in start_hours:
        rows = cases.get(h, {}).get(policy_name)
        if not rows or not rows[0].get("traj"):
            print(f"[plot] no trajectory captured for '{policy_name}' at start_hour={h}; skipped "
                  f"(re-run with collect_traj enabled, i.e. pass --matched-plot-dir)")
            continue
        traj = rows[0]["traj"]
        tod = [pt["time_of_day_hr"] for pt in traj]
        i_pack = [pt["i_pack_A"] for pt in traj]
        soc = [pt["soc"] for pt in traj]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        # Solar-window shading assumes the episode does not wrap past midnight,
        # true for every case tested here (episode_steps small relative to 24h).
        for ax in (ax1, ax2):
            ax.axvspan(TariffGenerator.SOLAR_START_HOUR, TariffGenerator.SOLAR_END_HOUR,
                       color="gold", alpha=0.25,
                       label="solar window (cheap)" if ax is ax1 else None)
            ax.grid(alpha=0.3)

        ax1.plot(tod, i_pack, color="#1f4e79", lw=1.5)
        ax1.set_ylabel("I_pack (A)")
        ax1.set_title(f"{policy_name}: start_hour={h:.0f}:00  "
                      f"final SOC={rows[0]['final_soc']:.3f}  "
                      f"%cheap-energy={rows[0]['pct_energy_cheap']:.1f}%")
        ax1.legend(loc="upper right", fontsize=8)

        ax2.plot(tod, soc, color="#2e7d32", lw=1.5)
        ax2.set_ylabel("SOC"); ax2.set_xlabel("time of day (hr)")

        fig.tight_layout()
        fname = os.path.join(out_dir, f"matched_traj_{policy_name}_h{int(h):02d}.png")
        fig.savefig(fname, dpi=130, bbox_inches="tight")
        plt.close(fig)
        saved.append(fname)
        print(f"[plot] wrote {fname}")
    return saved


def main():
    ap = argparse.ArgumentParser(description="Evaluate SAC EVCS policy vs baselines.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--episode-steps", type=int, default=None)
    ap.add_argument("--soc-init", type=float, default=None)
    ap.add_argument("--ambient-tier", type=int, default=None)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--csv", type=str, default=None,
                    help="Path to write per-episode summary CSV.")
    ap.add_argument("--save-traj", type=str, default=None, metavar="DIR",
                    help="Directory to save step-level trajectory CSVs "
                         "(one per policy, representative episode). "
                         "Use these with plot_current_vs_tod.py --real-data.")
    ap.add_argument("--matched-start-hours", type=str, default=None,
                    help="Comma-separated start hours (e.g. '4,10,14,19') for the "
                         "matched-case tariff-awareness diagnostic: every policy is "
                         "evaluated on an IDENTICAL scenario per hour (same start_hour, "
                         "soc_init, target, ambient_tier, episode_steps, seed). Runs IN "
                         "ADDITION to the existing random-episode evaluation above; does "
                         "not change it.")
    ap.add_argument("--matched-repeats", type=int, default=1,
                    help="Episodes per (policy, start_hour) matched case. With a forced "
                         "ambient_tier and only one NASA battery loaded per tier, each "
                         "case is already deterministic, so 1 is normally sufficient.")
    ap.add_argument("--matched-plot-dir", type=str, default=None, metavar="DIR",
                    help="If set together with --matched-start-hours, save one "
                         "current-vs-time-of-day figure per start hour for the learned "
                         "policy (solar window shaded).")
    ap.add_argument("--dt-seconds", type=float, default=None,
                    help="Override wall-clock seconds per control step (e.g. 60 for a "
                         "1-min control step). Combine with --episode-steps to set a "
                         "long-horizon window, e.g. --dt-seconds 60 --episode-steps 480 "
                         "for an 8h plug-in horizon. Default (None) leaves the config's "
                         "1 Hz fast-charge dt_seconds unchanged.")
    ap.add_argument("--headroom-check-hour", type=float, default=None,
                    help="If set, run the no-policy-needed tariff-headroom feasibility "
                         "check (charge_immediately vs a bang-bang delay_to_solar reference) "
                         "at this forced start_hour, before the rest of the evaluation. "
                         "Meant for long-horizon configs (see --dt-seconds).")
    ap.add_argument("--policy", type=str, default=None,
                    choices=["learned", "hybrid", "const_100A", "const_200A",
                             "cc_cv", "rule_based"],
                    help="Restrict the evaluation to a single named policy instead of "
                         "running all 6. Required (together with --forced-start-hour) "
                         "for --trace.")
    ap.add_argument("--forced-start-hour", type=float, default=None,
                    help="Force every episode in the standard evaluation loop (and the "
                         "--trace run, if given) to this start_hour instead of a random "
                         "draw, via the existing forced_start_hour() monkeypatch -- no "
                         "env/tariff_generator changes.")
    ap.add_argument("--trace", action="store_true",
                    help="Write a full step-level workflow trace CSV (one row per "
                         "env.step(): state vectors, observations, cost, reward) to "
                         "results/workflow_trace_{policy}_tier{ambient}_h{start_hour}.csv. "
                         "Requires --policy and --forced-start-hour. Logging/plotting "
                         "only -- does not affect the standard evaluation above it.")
    args = ap.parse_args()

    from stable_baselines3 import SAC

    cfg = apply_overrides(load_config(CONFIG_PATH),
                          args.episode_steps, args.soc_init, args.ambient_tier,
                          dt_seconds=args.dt_seconds)
    print(f"Evaluating: {args.model}")
    print(f"Task: steps={cfg['simulation']['episode_steps']} "
          f"soc_init={cfg['battery']['soc_init']} target={cfg['battery']['soc_target']} "
          f"ambient_tier={cfg['simulation'].get('ambient_tier')}")

    collect = args.save_traj is not None

    env = EVChargingEnv(config=cfg)
    soc_target = cfg["battery"]["soc_target"]
    i_max = cfg["pack"]["I_pack_max"]
    t_warn = cfg["battery"].get("tcell_warn", cfg["battery"]["tcell_max"] - 5.0)
    t_limit = cfg["battery"]["tcell_max"]
    v_taper = cfg["pack"]["Ns"] * cfg["battery"]["vcell_max"] * 0.97
    dt_h = float(cfg["simulation"]["dt_seconds"]) / 3600.0

    try:
        if args.headroom_check_hour is not None:
            quantify_tariff_headroom(env, soc_target, i_max, dt_h, t_limit,
                                      start_hour=args.headroom_check_hour, seed=args.seed)

        model = SAC.load(args.model)

        def learned(obs, info):
            a, _ = model.predict(obs, deterministic=True)
            return a

        # hybrid: the SAME frozen Stage B model as `learned`, wrapped so a
        # deterministic tariff_current_cap (utils/tariff_rule.py) clips its
        # proposed current. The DRL weights are never touched -- this is a
        # cap applied to its output, not a different model.
        hybrid_ctx = {
            "i_max": i_max,
            "soc_target": soc_target,
            "dt_seconds": cfg["simulation"]["dt_seconds"],
            "episode_steps": cfg["simulation"]["episode_steps"],
            "pack_capacity_Ah": cfg["pack"]["Q_pack_Ah"],
        }
        hybrid_ctrl = HybridController(model, hybrid_ctx)

        def hybrid(obs, info):
            return hybrid_ctrl.predict(obs, info=info, deterministic=True)

        policies = {
            "learned":    learned,
            "hybrid":     hybrid,
            "const_100A": make_const_policy(100.0),
            "const_200A": make_const_policy(200.0),
            "cc_cv":      make_cc_cv_policy(i_max, v_taper, t_warn),
            "rule_based": make_rule_based_policy(i_max, soc_target, t_warn, t_limit),
        }

        if args.policy:
            policies = {args.policy: policies[args.policy]}

        start_hour_ctx = (forced_start_hour(args.forced_start_hour)
                           if args.forced_start_hour is not None
                           else contextlib.nullcontext())

        all_rows = {}
        with start_hour_ctx:
            for name, pol in policies.items():
                np.random.seed(args.seed)   # SAME draws per policy => fair
                rows = [run_episode(env, pol, soc_target, collect_traj=collect,
                                     dt_h=dt_h, tcell_max_K=t_limit)
                        for _ in range(args.episodes)]
                all_rows[name] = rows
                summarize(name, rows)

        equal_success_table(all_rows)
        pareto_table(all_rows)

        if args.matched_start_hours:
            start_hours = [float(h.strip()) for h in args.matched_start_hours.split(",") if h.strip()]
            print("\n\n" + "#" * 108)
            print("# MATCHED-CASE TARIFF-AWARENESS DIAGNOSTIC")
            print(f"# start_hours={start_hours}  soc_init={cfg['battery']['soc_init']} "
                  f"target={soc_target} ambient_tier={cfg['simulation'].get('ambient_tier')} "
                  f"episode_steps={cfg['simulation']['episode_steps']} seed={args.seed} "
                  f"repeats={args.matched_repeats}")
            print("#" * 108)

            collect_for_plot = args.matched_plot_dir is not None
            cases = run_matched_cases(env, policies, soc_target, start_hours,
                                       dt_h=dt_h, tcell_max_K=t_limit, seed=args.seed,
                                       repeats=args.matched_repeats,
                                       collect_traj=collect_for_plot)
            for h in start_hours:
                matched_case_table(h, cases[h])

            tariff_awareness_summary(cases, start_hours)

            if args.matched_plot_dir:
                print(f"\nSaving matched-case trajectory plots to {args.matched_plot_dir}/")
                plot_matched_trajectories(cases, start_hours, args.matched_plot_dir)

        if args.csv:
            with open(args.csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["policy", "episode", "reward", "final_soc", "success",
                            "length", "cost_rs", "peak_tcore_C", "runaway", "soh_end"])
                for name, rows in all_rows.items():
                    for i, r in enumerate(rows):
                        w.writerow([name, i, r["reward"], r["final_soc"], r["success"],
                                    r["length"], r["cost_rs"], r["peak_tcore_C"],
                                    r["runaway"], r["soh_end"]])
            print(f"\nWrote per-episode results to {args.csv}")

        if args.save_traj:
            print(f"\nSaving trajectory CSVs to {args.save_traj}/")
            save_trajectories(all_rows, args.save_traj)
            print(f"\nNext step: run plot_current_vs_tod.py --real-data {args.save_traj}")

        if args.trace:
            if not args.policy or args.forced_start_hour is None:
                raise SystemExit("--trace requires --policy <name> and "
                                  "--forced-start-hour <hour>.")
            ambient_tier = cfg["simulation"].get("ambient_tier")
            print(f"\n[trace] running '{args.policy}' @ start_hour="
                  f"{args.forced_start_hour:.0f}:00 tier={ambient_tier} for the "
                  f"workflow trace CSV ...")
            with forced_start_hour(args.forced_start_hour):
                np.random.seed(args.seed)
                trace_rows = run_episode_trace(env, policies[args.policy], args.policy,
                                                soc_target, ambient_tier)
            trace_path = os.path.join(
                ROOT_DIR, "results",
                f"workflow_trace_{args.policy}_tier{int(ambient_tier)}"
                f"_h{int(args.forced_start_hour)}.csv")
            save_workflow_trace(trace_rows, trace_path)
            print(f"[trace] wrote {trace_path}  ({len(trace_rows)} steps)")

    finally:
        env.close()


if __name__ == "__main__":
    main()