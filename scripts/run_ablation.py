#!/usr/bin/env python3
# =============================================================
# run_ablation.py -- Task 4: does the SAC earn its place under the tariff
# cap, or would a naive constant current do just as well underneath the
# SAME deterministic deferral rule?
#
# Compares three controllers, ALL using the identical tariff_current_cap
# (utils/tariff_rule.py): rule_sac (= the hybrid controller), rule_const100,
# rule_const200 (cap applied to a flat 100A/200A "proposal" instead of the
# frozen SAC's output). Since all three share the same deferral logic, any
# WHEN-to-charge difference between them is attributable to the rule, not
# the SAC; the SAC's only possible marginal contribution is HOW it behaves
# once the cap allows charging (its thermal shaping) -- that is what this
# script isolates.
#
# Imports evaluate.py as a LIBRARY (EVChargingEnv, run_episode,
# forced_start_hour, apply_overrides, load_config) -- does not touch or
# re-run evaluate.py's own main()/policies dict, so it cannot interfere
# with any other process invoking `python evaluate.py` concurrently.
#
# Single persistent env/MATLAB-engine for the whole run (unlike
# run_hybrid_eval.py's subprocess-per-seed, which restarts MATLAB every
# seed) -- cheaper, since this script never needs to vary the underlying
# evaluate.py CLI surface, just call its functions directly.
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np


def mean(vals):
    """NaN-tolerant mean (see run_hybrid_eval.py's identical helper, added
    after statistics.stdev() crashed mid-sweep on NaN input -- i_cheap/i_exp
    are legitimately all-NaN at unreachable hours here too, so applying the
    same fix preemptively rather than risk the same crash mid-ablation)."""
    arr = np.asarray(list(vals), dtype=float)
    valid = arr[~np.isnan(arr)]
    return float(np.mean(valid)) if len(valid) > 0 else float("nan")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/ (for bare "import evaluate")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (for "policies.*")
import evaluate as ev  # noqa: E402 (reuse env/run_episode/forced_start_hour as a library)
from policies.hybrid_controller import HybridController, RuleCappedConstController  # noqa: E402

MODEL = "models/sac_evcs_20260623_100650_rc_B_thermal_final"
REACHABLE_LEARNED_LIKE_MAX = 5.0     # a "blind" rule_const must show ~0% cheap-E to call the start "expensive"
REACHABLE_RULE_SAC_MIN = 50.0        # rule_sac must show >50% cheap-E to call the window "reachable"


def run_episode_for(env, pol, soc_target, dt_h, t_limit, seed):
    np.random.seed(seed)
    return ev.run_episode(env, pol, soc_target, dt_h=dt_h, tcell_max_K=t_limit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", default="0,2,4,6,8,10,12,14,16,18,20,22")
    ap.add_argument("--seeds", default="11,1234,2025,7,99")
    ap.add_argument("--ambient-tier", type=int, default=43)
    ap.add_argument("--episode-steps", type=int, default=480)
    ap.add_argument("--dt-seconds", type=float, default=60)
    ap.add_argument("--soc-init", type=float, default=0.50)
    ap.add_argument("--out", default="results/ablation.txt")
    ap.add_argument("--out-csv", default="results/ablation_raw.csv")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    hours = [float(h) for h in args.hours.split(",")]
    tier = args.ambient_tier

    cfg = ev.apply_overrides(ev.load_config(ev.CONFIG_PATH), args.episode_steps,
                              args.soc_init, tier, dt_seconds=args.dt_seconds)
    soc_target = cfg["battery"]["soc_target"]
    t_limit = cfg["battery"]["tcell_max"]
    dt_h = float(cfg["simulation"]["dt_seconds"]) / 3600.0

    print(f"Ablation run: tier={tier}C seeds={seeds} hours={hours}")
    env = ev.EVChargingEnv(config=cfg)
    rows = []
    raw = defaultdict(list)   # (hour, policy, metric) -> [values across seeds]

    try:
        from stable_baselines3 import SAC
        model = SAC.load(MODEL)

        ctx = {
            "i_max": cfg["pack"]["I_pack_max"],
            "soc_target": soc_target,
            "dt_seconds": cfg["simulation"]["dt_seconds"],
            "episode_steps": cfg["simulation"]["episode_steps"],
            "pack_capacity_Ah": cfg["pack"]["Q_pack_Ah"],
        }

        # ONE persistent controller instance per policy, reused across every
        # hour/seed in this run (matches how evaluate.py's own main()
        # constructs hybrid_ctrl once) -- constructing fresh inside a
        # per-step closure would reset its episode-tracking state every step.
        rule_sac_ctrl = HybridController(model, ctx, debug_steps=0)
        rule_c100_ctrl = RuleCappedConstController(100.0, ctx)
        rule_c200_ctrl = RuleCappedConstController(200.0, ctx)
        policies = {
            "rule_sac":      lambda obs, info: rule_sac_ctrl.predict(obs, info=info),
            "rule_const100": lambda obs, info: rule_c100_ctrl.predict(obs, info=info),
            "rule_const200": lambda obs, info: rule_c200_ctrl.predict(obs, info=info),
        }

        for hour in hours:
            with ev.forced_start_hour(hour):
                for name, pol in policies.items():
                    for seed in seeds:
                        r = run_episode_for(env, pol, soc_target, dt_h, t_limit, seed)
                        row = {
                            "seed": seed, "start_hour": hour, "policy": name,
                            "cost": r["cost_rs"], "peakT": r["peak_tcore_C"],
                            "final_soc": r["final_soc"], "length": r["length"],
                            "soh": r["soh_end"], "pct_cheap_E": r["pct_energy_cheap"],
                            "i_cheap": r["avg_i_cheap"], "i_exp": r["avg_i_expensive"],
                            "i_overall": r["avg_i_overall"],
                            "success": r["success"] * 100.0,
                        }
                        rows.append(row)
                        for k, v in row.items():
                            if k not in ("seed", "start_hour", "policy"):
                                raw[(hour, name, k)].append(v)
    finally:
        env.close()

    os.makedirs("results", exist_ok=True)
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    lines = []
    def log(s=""):
        lines.append(s); print(s)

    log("=" * 78)
    log(f"ABLATION: rule+SAC vs rule+flat-current, ambient_tier={tier}C, seeds={seeds}")
    log("=" * 78)

    hours_sorted = sorted({h for (h, _, _) in raw})
    # identify reachable-expensive hours from rule_sac's own pct_cheap_E
    # (it's the only one of the three with any logic-independent ability to
    # actually verify reachability via the SAC; rule_const100/200 share the
    # IDENTICAL deferral rule so will show the same reachability pattern).
    reachable = [h for h in hours_sorted
                 if mean(raw.get((h, "rule_sac", "pct_cheap_E"), [0])) >= REACHABLE_RULE_SAC_MIN]
    log(f"\nReachable-expensive hours (rule_sac pct_cheap_E >= {REACHABLE_RULE_SAC_MIN}%): {reachable}")

    log(f"\n{'hour':>6}{'policy':<14}{'cost(Rs)':>10}{'peakT(C)':>10}{'pct_cheap%':>11}{'I_cheap':>9}{'I_exp':>9}")
    for hour in hours_sorted:
        for name in policies:
            costs = raw.get((hour, name, "cost"), [])
            if not costs:
                continue
            log(f"{hour:>6.0f}{name:<14}{mean(costs):>10.2f}"
                f"{mean(raw[(hour, name, 'peakT')]):>10.1f}"
                f"{mean(raw[(hour, name, 'pct_cheap_E')]):>11.1f}"
                f"{mean(raw[(hour, name, 'i_cheap')]):>9.1f}"
                f"{mean(raw[(hour, name, 'i_exp')]):>9.1f}")

    log("\n" + "-" * 78)
    log("AT MATCHED COST, DOES rule+SAC WIN ON THERMAL MARGIN / peakT?")
    log("-" * 78)
    any_win, any_loss, any_unmatched = False, False, False
    for hour in reachable:
        sac_cost = mean(raw.get((hour, "rule_sac", "cost"), [float("nan")]))
        sac_peak = mean(raw.get((hour, "rule_sac", "peakT"), [float("nan")]))
        for flat_name in ("rule_const100", "rule_const200"):
            flat_cost = mean(raw.get((hour, flat_name, "cost"), [float("nan")]))
            flat_peak = mean(raw.get((hour, flat_name, "peakT"), [float("nan")]))
            cost_gap_pct = abs(sac_cost - flat_cost) / flat_cost * 100.0 if flat_cost else float("nan")
            matched = cost_gap_pct <= 10.0
            verdict = "WIN (lower peakT)" if sac_peak < flat_peak else (
                      "TIE" if abs(sac_peak - flat_peak) < 0.05 else "LOSE (higher peakT)")
            if not matched:
                any_unmatched = True
            elif sac_peak < flat_peak:
                any_win = True
            elif sac_peak > flat_peak:
                any_loss = True
            log(f"  hour={hour:>4.0f}  rule_sac cost=Rs{sac_cost:7.2f} peakT={sac_peak:5.1f}C  vs  "
                f"{flat_name} cost=Rs{flat_cost:7.2f} peakT={flat_peak:5.1f}C  "
                f"(cost gap {cost_gap_pct:4.1f}%, {'MATCHED' if matched else 'NOT MATCHED'}) -> {verdict}")

    log("\n" + "-" * 78)
    log("SIGNAL-2 SURVIVAL: does the ORIGINAL signal-2 modulation persist for rule+flat too?")
    log("-" * 78)
    log("(Replicates the original definition EXACTLY: avg_i_overall (whole-episode mean")
    log(" current), grouped by whether the episode's START hour itself is in the solar")
    log(" window (cheap-start) or not (expensive-start) -- NOT the reachable/unreachable")
    log(" split above, and NOT the within-regime i_cheap/i_exp rates in the table above.")
    log(" This is what originally measured hybrid diffI=+93.7A; checking if a flat-current")
    log(" policy under the SAME cap shows the same modulation, i.e. whether it's the rule's")
    log(" doing or the SAC's. If yes, the SAC's only possible edge is thermal/efficiency")
    log(" shaping WITHIN the unclipped charge phase, not the modulation itself.)")
    cheap_start_hours = [h for h in hours_sorted if ev.TariffGenerator.is_solar_hour(h)]
    expensive_start_hours = [h for h in hours_sorted if not ev.TariffGenerator.is_solar_hour(h)]
    log(f"  cheap-start hours={cheap_start_hours}   expensive-start hours={expensive_start_hours}")
    for name in policies:
        i_cheap_h = mean([mean(raw.get((h, name, "i_overall"), [float("nan")])) for h in cheap_start_hours]) \
            if cheap_start_hours else float("nan")
        i_exp_h = mean([mean(raw.get((h, name, "i_overall"), [float("nan")])) for h in expensive_start_hours]) \
            if expensive_start_hours else float("nan")
        log(f"  {name:<14} I@cheap-start-h={i_cheap_h:7.1f}  I@exp-start-h={i_exp_h:7.1f}  "
            f"diffI={i_cheap_h - i_exp_h:+7.1f}")

    log("\n" + "=" * 78)
    log("VERDICT (Task 4) -- reported plainly, win or not")
    log("=" * 78)
    if not reachable:
        log("No reachable-expensive hours found at this tier/hour set -- cannot evaluate "
            "the ablation's central question here.")
    elif any_win and not any_loss:
        log("rule+SAC beats rule+flat-current on peak temperature at matched cost, at every "
            "reachable-expensive hour tested. The SAC's thermal shaping survives under the cap.")
    elif any_loss and not any_win:
        log("rule+SAC does NOT beat rule+flat-current on peak temperature at matched cost -- "
            "a naive constant current under the SAME rule does as well or better. "
            "Do not claim a SAC thermal advantage from this data.")
    else:
        log("Mixed result: rule+SAC wins on peak temperature at some reachable-expensive hours "
            "and loses at others. Report the per-hour table above, not a single verdict.")
    if any_unmatched:
        log("\nNOTE: some comparisons above were NOT at matched cost (>10% cost gap) -- "
            "those peakT comparisons are flagged 'NOT MATCHED' in the table and should be "
            "read with that caveat, not folded into the headline verdict.")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {args.out}, {args.out_csv}")


if __name__ == "__main__":
    main()
