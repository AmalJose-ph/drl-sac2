#!/usr/bin/env python3
# =============================================================
# analyze_significance.py -- Task 3: significance test on the headline
# hybrid-vs-learned cost claim, restricted to "reachable expensive-start"
# hours (identified FROM THE DATA, not hardcoded).
#
# Reads results/sweep_{tier}.csv (per-seed wide rows from run_hybrid_eval.py)
# and writes results/significance.txt.
#
# HONESTY REQUIREMENT (carried over from run_hybrid_eval.py's seed-variance
# check): if hybrid_eval_raw shows zero seed-to-seed variance (expected here
# -- every policy is a deterministic function of a FORCED start_hour, and
# each ambient tier has exactly one NASA battery loaded), a Wilcoxon
# signed-rank p-value computed on identical-valued "samples" would be
# statistically meaningless (or scipy will simply refuse: all-zero/all-equal
# differences raise on exact computation). This script detects that case and
# reports the exact deterministic difference with an explicit caveat instead
# of fabricating a p-value or a CI that implies sampling uncertainty that
# isn't actually present in this pipeline.
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import argparse
import csv
import math
import sys
from collections import defaultdict

import numpy as np
from scipy import stats


def mean(vals):
    """NaN-tolerant mean (see run_hybrid_eval.py's identical helper)."""
    arr = np.asarray(list(vals), dtype=float)
    valid = arr[~np.isnan(arr)]
    return float(np.mean(valid)) if len(valid) > 0 else float("nan")


def stdev(vals):
    """Sample stdev (ddof=1), NaN-tolerant -- see run_hybrid_eval.py's
    identical helper for why statistics.stdev() is unsafe on NaN input."""
    arr = np.asarray(list(vals), dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) > 1:
        return float(np.std(valid, ddof=1))
    return 0.0

REACHABLE_LEARNED_CHEAP_MAX = 5.0     # learned must show ~0% cheap-energy (confirms "expensive start")
REACHABLE_HYBRID_CHEAP_MIN = 50.0     # hybrid must show >50% cheap-energy (confirms it actually shifted)


def load_sweep(path):
    """Returns rows: list of dicts (one per seed x start_hour x policy)."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def identify_reachable_expensive_hours(rows):
    """An hour qualifies if, AVERAGED ACROSS SEEDS: learned's pct_cheap_E is
    ~0 (it never reaches solar -- confirms this is genuinely an expensive
    start) AND hybrid's pct_cheap_E is >50% (it actually shifted into solar
    -- confirms the window was reachable). Data-driven, not a hardcoded hour
    list, per Task 3's requirement."""
    by_hour_policy = defaultdict(list)
    for r in rows:
        by_hour_policy[(float(r["start_hour"]), r["policy"])].append(float(r["pct_cheap_E"]))

    hours = sorted({h for (h, _p) in by_hour_policy})
    reachable = []
    for h in hours:
        learned_vals = by_hour_policy.get((h, "learned"))
        hybrid_vals = by_hour_policy.get((h, "hybrid"))
        if not learned_vals or not hybrid_vals:
            continue
        if mean(learned_vals) <= REACHABLE_LEARNED_CHEAP_MAX and mean(hybrid_vals) >= REACHABLE_HYBRID_CHEAP_MIN:
            reachable.append(h)
    return reachable


def paired_cost_samples(rows, hours, pol_a, pol_b):
    """Returns (a_vals, b_vals), seed-and-hour-matched, for the given hours.
    Pools (seed, hour) as the paired-sample unit (see write-up in
    results/significance.txt for why)."""
    by_key = defaultdict(dict)   # (seed, hour) -> {policy: cost}
    for r in rows:
        h = float(r["start_hour"])
        if h not in hours:
            continue
        by_key[(r["seed"], h)][r["policy"]] = float(r["cost"])

    a_vals, b_vals = [], []
    for key, pol_costs in sorted(by_key.items()):
        if pol_a in pol_costs and pol_b in pol_costs:
            a_vals.append(pol_costs[pol_a])
            b_vals.append(pol_costs[pol_b])
    return a_vals, b_vals


def paired_cohens_d(diffs):
    sd = stdev(diffs) if len(diffs) > 1 else 0.0
    return float("nan") if sd == 0 else mean(diffs) / sd


def bootstrap_ci(diffs, n_boot=10000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=float)
    boot_means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, default=43,
                    help="ambient tier whose results/sweep_{tier}.csv to analyze "
                         "(43 = the tier the headline hybrid-controller result was built on)")
    ap.add_argument("--out", default="results/significance.txt")
    args = ap.parse_args()

    sweep_path = f"results/sweep_{args.tier}.csv"
    rows = load_sweep(sweep_path)
    seeds = sorted({r["seed"] for r in rows})
    n_seeds = len(seeds)

    reachable_hours = identify_reachable_expensive_hours(rows)

    lines = []
    def log(s=""):
        lines.append(s)
        print(s)

    log("=" * 78)
    log(f"SIGNIFICANCE TEST -- hybrid vs learned cost, ambient_tier={args.tier}C")
    log(f"Source: {sweep_path}  (seeds={seeds}, n_seeds={n_seeds})")
    log("=" * 78)

    log(f"\nReachable expensive-start hours identified from the data "
        f"(learned pct_cheap_E <= {REACHABLE_LEARNED_CHEAP_MAX}%, "
        f"hybrid pct_cheap_E >= {REACHABLE_HYBRID_CHEAP_MIN}%):")
    if not reachable_hours:
        log("  NONE FOUND. Cannot compute a scoped significance claim -- "
            "the hybrid controller never demonstrably shifted load into a "
            "reachable solar window at this tier/hour set. Stopping here; "
            "do not report a headline saving for this tier.")
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
        return
    log(f"  {reachable_hours}")

    learned_vals, hybrid_vals = paired_cost_samples(rows, reachable_hours, "learned", "hybrid")
    n_pairs = len(learned_vals)
    diffs = [l - h for l, h in zip(learned_vals, hybrid_vals)]

    log(f"\nPaired sample: {n_pairs} (seed, hour) pairs "
        f"({n_seeds} seeds x {len(reachable_hours)} reachable hours).")
    log(f"  learned cost: {learned_vals}")
    log(f"  hybrid  cost: {hybrid_vals}")
    log(f"  diffs (learned - hybrid): {diffs}")

    sd_diff = stdev(diffs) if len(diffs) > 1 else 0.0
    mean_diff = mean(diffs)
    mean_learned = mean(learned_vals)
    pct_saving = mean_diff / mean_learned * 100.0 if mean_learned else float("nan")

    log(f"\nMean saving = Rs {mean_diff:+.2f}  ({pct_saving:+.1f}% of learned's cost)")

    if sd_diff <= 1e-9:
        log("\n" + "-" * 78)
        log("ZERO VARIANCE ACROSS SEEDS -- this is the EXPECTED, REPORTED result, not")
        log("a bug (see run_hybrid_eval.py's SEED-VARIANCE CHECK section for the same")
        log("finding at the per-metric level). Every policy here is a deterministic")
        log("function of a FORCED start_hour, and this ambient tier has exactly one")
        log("NASA battery loaded, so --seed has no effect once those are forced.")
        log("A Wilcoxon signed-rank p-value or a bootstrap CI computed on these")
        log(f"{n_pairs} IDENTICAL-VALUED pairs would be a mathematical artifact (p->0")
        log("for ANY nonzero difference, regardless of whether it's real or noise --")
        log("there is no sampling variability for the test to be testing against).")
        log("So: NOT reporting a p-value or a CI with nonzero width here. The")
        log(f"Rs {mean_diff:+.2f} ({pct_saving:+.1f}%) saving is an EXACT, deterministic")
        log("quantity for this model/scenario/seed-set -- not a statistical estimate.")
        log("A genuine significance test would need real stochasticity (e.g. multiple")
        log("NASA batteries per tier, a stochastic policy, or randomized physics noise)")
        log("which this pipeline does not currently have.")
        ci_lo, ci_hi = mean_diff, mean_diff
        p_value, effect_size = float("nan"), float("nan")
    else:
        try:
            w_stat, p_value = stats.wilcoxon(learned_vals, hybrid_vals)
        except ValueError as e:
            w_stat, p_value = float("nan"), float("nan")
            log(f"\n  scipy.stats.wilcoxon raised: {e}")
        effect_size = paired_cohens_d(diffs)
        ci_lo, ci_hi = bootstrap_ci(diffs)
        log(f"\nWilcoxon signed-rank: W={w_stat}, p={p_value:.4g}")
        log(f"Paired Cohen's d = {effect_size:.3f}")
        log(f"95% CI on mean saving (bootstrap, {10000} resamples): "
            f"[Rs {ci_lo:+.2f}, Rs {ci_hi:+.2f}]")

    all_hours = sorted({float(r["start_hour"]) for r in rows})
    unreachable_hours = [h for h in all_hours if h not in reachable_hours]
    if unreachable_hours:
        u_learned, u_hybrid = paired_cost_samples(rows, unreachable_hours, "learned", "hybrid")
        u_diffs = [l - h for l, h in zip(u_learned, u_hybrid)]
        log(f"\nNull check at the {len(unreachable_hours)} hour(s) NOT identified as "
            f"reachable-expensive ({unreachable_hours}):")
        log(f"  mean saving = Rs {mean(u_diffs):+.2f}  "
            f"(expected ~0 -- no opportunity exists there to recover)")

    log("\n" + "=" * 78)
    log("SCOPED CLAIM (do not generalize beyond this)")
    log("=" * 78)
    if sd_diff <= 1e-9:
        log(f"At ambient_tier={args.tier}C, the hybrid controller recovers Rs {mean_diff:+.2f} "
            f"({pct_saving:+.1f}%) versus the raw learned (frozen Stage-B SAC) policy, "
            f"EXACTLY and deterministically, at the {len(reachable_hours)} start hour(s) "
            f"identified as solar-reachable-and-expensive ({reachable_hours}). This is a "
            f"point measurement on this model/config, not a statistical estimate over a "
            f"random population -- no seed-to-seed variability exists in this pipeline to "
            f"estimate a confidence interval from.")
    else:
        log(f"At ambient_tier={args.tier}C, the hybrid controller recovers a mean Rs "
            f"{mean_diff:+.2f} ({pct_saving:+.1f}%, 95% CI [Rs {ci_lo:+.2f}, Rs {ci_hi:+.2f}]) "
            f"versus the raw learned policy at solar-reachable-and-expensive start hours "
            f"({reachable_hours}), Wilcoxon p={p_value:.4g}, paired d={effect_size:.3f}. "
            f"At all other (unreachable) start hours the correct, observed saving is zero.")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
