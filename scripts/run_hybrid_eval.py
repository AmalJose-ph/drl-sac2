#!/usr/bin/env python3
"""
run_hybrid_eval.py  --  paper-grade evaluation of the hybrid controller.

Wraps the existing evaluate.py (does NOT replace it). For each seed it invokes
evaluate.py with the long-horizon matched-start config, parses the per-policy
summary, and aggregates mean +/- std across seeds. Emits:
  - results/hybrid_eval_raw.csv      (every seed x policy x metric)
  - results/hybrid_eval_summary.csv  (mean +/- std per policy x metric)
  - console table for quick read

Assumes evaluate.py already supports: --model --episodes --dt-seconds
--episode-steps --soc-init --ambient-tier --seed --matched-start-hours
--headroom-check-hour  (confirmed present from the hybrid build).

>>> Before running, verify the regex in parse_eval_output() matches your
    evaluate.py's actual print format. Run evaluate.py once, eyeball a
    "=== policy (n=..) ===" block, and adjust the patterns if needed.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np


def mean(vals):
    """NaN-tolerant mean. Plain statistics.mean() is fine with NaN inputs
    (just propagates), but its sibling stdev() below is not -- using the
    same numpy-based implementation for both keeps them consistent."""
    arr = np.asarray(list(vals), dtype=float)
    valid = arr[~np.isnan(arr)]
    return float(np.mean(valid)) if len(valid) > 0 else float("nan")


def stdev(vals):
    """Sample stdev (ddof=1, matching statistics.stdev's convention), NaN-
    tolerant. Python 3.12's statistics.stdev()/variance() can raise
    'AttributeError: float object has no attribute numerator' on NaN-
    containing input (an internal exact-Fraction-conversion edge case) --
    this killed the tier 43 and tier 24 aggregation runs (i_cheap/i_exp are
    legitimately all-NaN at hours where a policy never has any cheap-tariff
    or expensive-tariff steps at all). numpy operates on floats directly,
    so it doesn't hit that path."""
    arr = np.asarray(list(vals), dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) > 1:
        return float(np.std(valid, ddof=1))
    return 0.0

EVALUATE_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py")
MODEL = "models/sac_evcs_20260623_100650_rc_B_thermal_final"
POLICIES = ["learned", "hybrid", "const_100A", "const_200A", "cc_cv", "rule_based"]
# 5 seeds. Deliberately avoids 12345 -- that seed is already in use by other
# evaluate.py/run_hybrid_eval.py processes running concurrently on this
# machine (see git log); using a disjoint set avoids colliding with their
# --matched-plot-dir output paths.
SEEDS = [11, 1234, 2025, 7, 99]
AMBIENT = 43   # default tier; override with --ambient-tier (4 / 24 / 43)

# Full-day start-hour sweep (reachability boundary visible).
SWEEP_HOURS = "0,2,4,6,8,10,12,14,16,18,20,22"

# Metrics carried through the wide-format sweep CSVs.
WIDE_METRICS = ["cost", "peakT", "final_soc", "length", "soh",
                 "pct_cheap_E", "i_cheap", "i_exp", "success"]


def run_eval(seed, hours, ambient, episode_steps=480, dt=60, soc_init=0.50, headroom_hour=6):
    """Invoke evaluate.py for one seed at one ambient tier, return its stdout."""
    cmd = [
        sys.executable, EVALUATE_PY,
        "--model", MODEL,
        "--episodes", "2",
        "--dt-seconds", str(dt),
        "--episode-steps", str(episode_steps),
        "--soc-init", str(soc_init),
        "--ambient-tier", str(ambient),
        "--seed", str(seed),
        "--matched-start-hours", hours,
        "--headroom-check-hour", str(headroom_hour),
        "--matched-plot-dir", f"diagnostics_hybrid_seed{seed}_tier{ambient}",
    ]
    print(f"[seed {seed} tier {ambient}] {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout); print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"evaluate.py failed for seed {seed} tier {ambient}")
    return res.stdout


def parse_eval_output(text):
    """
    Parse the per-policy '=== name (n=..) ===' summary blocks.
    DO NOT USE THIS FOR CROSS-POLICY COMPARISON: each policy's episodes in
    that block use evcs_env.py's uncontrolled random_start_hour() (it does
    not respect np.random.seed -- see evaluate.py's forced_start_hour
    docstring), so learned/hybrid/etc. are NOT on the same start_hour here.
    Kept only for back-compat / spot-checking; parse_matched_case_output()
    below is what main() actually uses.
    Returns {policy: {metric: float}}.
    """
    out = {}
    # split on the policy header
    blocks = re.split(r"===\s*(\w+)\s*\(n=\d+\)\s*===", text)
    # blocks: ['', 'learned', '<body>', 'const_100A', '<body>', ...]
    for i in range(1, len(blocks) - 1, 2):
        name = blocks[i]
        body = blocks[i + 1]
        m = {}
        def grab(label, pat):
            r = re.search(pat, body)
            if r:
                m[label] = float(r.group(1))
        grab("success",  r"success rate\s*:\s*([\d.]+)%")
        grab("final_soc", r"final SOC\s*:\s*([\d.]+)")
        grab("ep_len",   r"episode length\s*:\s*([\d.]+)")
        grab("cost",     r"energy cost\s*:\s*Rs\s*([\d.]+)")
        grab("peakT",    r"peak core T\s*:\s*([\d.]+)")
        grab("soh",      r"SOH at end\s*:\s*([\d.]+)")
        grab("reward",   r"mean reward\s*:\s*([\d.-]+)")
        if name in POLICIES:
            out[name] = m
    return out


# Matches one MATCHED CASE section header and captures its start_hour.
_HOUR_HEADER_RE = re.compile(r"MATCHED CASE: start_hour=([\d.]+):00")

# Matches one policy row of a MATCHED CASE table, e.g.:
#   "hybrid         100%     0.900   313     60.77     100.0    140.9      0.0    12.16          2.6     47.4   0.99692"
# columns: policy succ% finalSOC len cost(Rs) %cheap-E I_cheap I_exp E(kWh) minMargin(C) peakT(C) SOH
# Fields are fixed-width with NO guaranteed separating space (e.g. "100%"
# has no space before the literal '%'), so this uses [ \t]* (not \s*, to
# never cross a newline) between every field rather than relying on a
# single-space split.
_MATCHED_ROW_RE = re.compile(
    r"^(?P<policy>\w+)[ \t]*(?P<succ>\d+)%[ \t]*(?P<final_soc>[\d.]+)[ \t]*(?P<length>\d+)[ \t]*"
    r"(?P<cost>[\d.]+)[ \t]*(?P<pct_cheap>-?[\d.]+)[ \t]*(?P<i_cheap>nan|-?[\d.]+)[ \t]*"
    r"(?P<i_exp>nan|-?[\d.]+)[ \t]*(?P<energy_kwh>[\d.]+)[ \t]*(?P<min_margin>-?[\d.]+)[ \t]*"
    r"(?P<peakT>-?[\d.]+)[ \t]*(?P<soh>[\d.]+)[ \t]*$",
    re.MULTILINE,
)


def parse_matched_case_output(text, policies=None):
    """Parse evaluate.py's per-start-hour 'MATCHED CASE: start_hour=H:00'
    tables -- where every policy DOES see the identical forced start_hour
    (and therefore the identical tariff/ambient-timing scenario), unlike
    the '=== ===' legacy block. This is the only fair cross-policy
    comparison evaluate.py produces.

    Returns {hour: {policy: {metric: float}}} with metrics:
    success, final_soc, length, cost, pct_cheap_E, i_cheap, i_exp,
    energy_kwh, min_margin, peakT, soh.
    """
    parts = _HOUR_HEADER_RE.split(text)
    # parts = [preamble, "4.0", block_4, "10.0", block_10, ...]
    out = {}
    for i in range(1, len(parts) - 1, 2):
        hour = float(parts[i])
        block_text = parts[i + 1]
        rows = {}
        for rm in _MATCHED_ROW_RE.finditer(block_text):
            d = rm.groupdict()
            name = d["policy"]
            if policies is not None and name not in policies:
                continue

            def _num(key):
                v = d[key]
                return float("nan") if v == "nan" else float(v)

            rows[name] = {
                "success":     _num("succ"),
                "final_soc":   _num("final_soc"),
                "length":      _num("length"),
                "cost":        _num("cost"),
                "pct_cheap_E": _num("pct_cheap"),
                "i_cheap":     _num("i_cheap"),
                "i_exp":       _num("i_exp"),
                "energy_kwh":  _num("energy_kwh"),
                "min_margin":  _num("min_margin"),
                "peakT":       _num("peakT"),
                "soh":         _num("soh"),
            }
        out[hour] = rows
    return out


def load_raw_from_csv(tier):
    """Rebuild raw[(hour, policy, metric)] and wide_rows from an EXISTING
    results/sweep_{tier}.csv -- no evaluate.py invocation, no MATLAB engine.
    Used by --reaggregate-only to recover from a bug in the aggregation
    step (e.g. the NaN/stdev crash) without re-running already-good episode
    data."""
    raw_path_existing = f"results/sweep_{tier}.csv"
    if not os.path.isfile(raw_path_existing):
        raise FileNotFoundError(
            f"--reaggregate-only needs {raw_path_existing} to already exist.")
    raw = defaultdict(list)
    wide_rows = []
    with open(raw_path_existing, newline="") as f:
        for r in csv.DictReader(f):
            row = {"seed": int(r["seed"]), "start_hour": float(r["start_hour"]),
                   "policy": r["policy"]}
            for metric in WIDE_METRICS:
                val = float(r[metric])
                row[metric] = val
                raw[(row["start_hour"], row["policy"], metric)].append(val)
            wide_rows.append(row)
    return raw, wide_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", default=SWEEP_HOURS,
                    help="comma-separated matched start hours")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--ambient-tier", type=int, default=AMBIENT,
                    help="NASA ambient tier: 4 (cold), 24 (mild), 43 (hot, default)")
    ap.add_argument("--quick", action="store_true",
                    help="single seed (99), hours 4,6,19 (smoke test)")
    ap.add_argument("--reaggregate-only", action="store_true",
                    help="Skip evaluate.py / the MATLAB engine entirely -- rebuild "
                         "results/sweep_{tier}_agg.csv from the already-saved "
                         "results/sweep_{tier}.csv raw data.")
    args = ap.parse_args()

    tier = args.ambient_tier
    if args.quick:
        seeds = [99]; hours = "4,6,19"
    else:
        seeds = [int(s) for s in args.seeds.split(",")]; hours = args.hours

    os.makedirs("results", exist_ok=True)

    if args.reaggregate_only:
        raw, wide_rows = load_raw_from_csv(tier)
        seeds = sorted({row["seed"] for row in wide_rows})
        hours = ",".join(str(int(h)) if h == int(h) else str(h)
                          for h in sorted({row["start_hour"] for row in wide_rows}))
        print(f"--reaggregate-only: loaded {len(wide_rows)} rows from "
              f"results/sweep_{tier}.csv (seeds={seeds}); no episodes run.")
    else:
        # raw[(hour, policy, metric)] -> list of per-seed values
        raw = defaultdict(list)
        wide_rows = []   # one row per (seed, start_hour, policy), all metrics as columns

        for seed in seeds:
            text = run_eval(seed, hours, tier)
            # parse_matched_case_output(), NOT parse_eval_output(): every policy
            # must see the IDENTICAL forced start_hour for the comparison to be
            # fair (the '=== ===' block uses uncontrolled random start hours
            # per policy -- see parse_eval_output's docstring).
            parsed = parse_matched_case_output(text, policies=POLICIES)
            if not parsed:
                raise RuntimeError(
                    f"seed {seed} tier {tier}: parse_matched_case_output() found "
                    f"NO 'MATCHED CASE: start_hour=H:00' tables in evaluate.py's "
                    f"output -- did its output format change? (dumping first "
                    f"2000 chars below)\n{text[:2000]}"
                )
            for hour, policies_at_hour in parsed.items():
                for pol, metrics in policies_at_hour.items():
                    row = {"seed": seed, "start_hour": hour, "policy": pol}
                    for metric in WIDE_METRICS:
                        val = metrics.get(metric, float("nan"))
                        row[metric] = val
                        raw[(hour, pol, metric)].append(val)
                    wide_rows.append(row)

    raw_path = f"results/sweep_{tier}.csv"
    agg_path = f"results/sweep_{tier}_agg.csv"

    # per-seed wide csv: one row per (seed, start_hour, policy)
    with open(raw_path, "w", newline="") as f:
        fieldnames = ["seed", "start_hour", "policy"] + WIDE_METRICS
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(wide_rows)

    # aggregated wide csv: mean_std per metric, one row per (start_hour, policy)
    hours_sorted = sorted({h for (h, _, _) in raw})
    with open(agg_path, "w", newline="") as f:
        agg_fields = (["start_hour", "policy"]
                      + [f"{m}_{stat}" for m in WIDE_METRICS for stat in ("mean", "std")]
                      + ["n"])
        w = csv.writer(f)
        w.writerow(agg_fields)
        for hour in hours_sorted:
            for pol in POLICIES:
                vals = raw.get((hour, pol, "cost"), [])
                if not vals:
                    continue
                row = [hour, pol]
                for metric in WIDE_METRICS:
                    mvals = raw.get((hour, pol, metric), [])
                    mu = mean(mvals) if mvals else float("nan")
                    sd = stdev(mvals) if len(mvals) > 1 else 0.0
                    row += [f"{mu:.4f}", f"{sd:.4f}"]
                row.append(len(vals))
                w.writerow(row)

    print(f"\n{'='*78}\nHYBRID EVAL SUMMARY  (ambient_tier={tier}C, seeds={seeds}, hours={hours})\n{'='*78}")
    for hour in hours_sorted:
        print(f"\n=== start_hour={hour:.0f}:00 ===")
        print(f"{'policy':<12}{'succ%':>7}{'cost(Rs)':>10}{'peakT(C)':>10}{'pct_cheap%':>11}")
        for pol in POLICIES:
            vals = raw.get((hour, pol, "cost"), [])
            if not vals:
                continue
            succ_mu = mean(raw.get((hour, pol, "success"), [float("nan")]))
            peakT_mu = mean(raw.get((hour, pol, "peakT"), [float("nan")]))
            pct_mu = mean(raw.get((hour, pol, "pct_cheap_E"), [float("nan")]))
            print(f"{pol:<12}{succ_mu:>6.0f}%{mean(vals):>10.2f}{peakT_mu:>10.1f}{pct_mu:>11.1f}")

    # ---- seed-variance check: REPORT, do not hide a degenerate (std=0) result ----
    print(f"\n{'='*78}\nSEED-VARIANCE CHECK (ambient_tier={tier}C, seeds={seeds}, n={len(seeds)})\n{'='*78}")
    nonzero = [(hour, pol, metric, vals, stdev(vals)) for (hour, pol, metric), vals in raw.items()
               if len(vals) > 1 and stdev(vals) > 1e-9]
    if nonzero:
        print(f"  {len(nonzero)} (hour, policy, metric) combinations have NONZERO std:")
        for hour, pol, metric, vals, sd in nonzero[:20]:
            print(f"    hour={hour:>4.0f} {pol:<11} {metric:<12} std={sd:.6f}  values={vals}")
        if len(nonzero) > 20:
            print(f"    ... and {len(nonzero) - 20} more")
    else:
        print("  std == 0 for EVERY (start_hour, policy, metric) across all seeds.")
        print("  REASON, not an artifact: every policy evaluated is a deterministic")
        print("  function of (obs, info) -- SAC via .predict(deterministic=True),")
        print("  the hand-coded baselines and the tariff-cap rule are pure functions")
        print("  -- start_hour is FORCED identically across seeds by evaluate.py's")
        print(f"  matched-case machinery (not drawn at random), and ambient_tier={tier}")
        print("  has exactly ONE NASA battery loaded in data/nasa/extracted/ (no")
        print("  battery-id draw to vary). --seed therefore has NO effect once")
        print("  start_hour and ambient are forced: these 5 'seeds' are 5 identical")
        print("  replicates of one deterministic computation, not 5 independent")
        print("  samples. Do not report a confidence interval computed from these")
        print("  as if it reflected sampling uncertainty -- there isn't any here.")

    # headline check: the hybrid-vs-learned split must actually be visible
    # PER HOUR (this is exactly what the old '=== ===' parser could not show,
    # since it conflated each policy's own uncontrolled random start_hour).
    print(f"\n{'='*78}\nHEADLINE CHECK: hybrid vs learned cost, per start_hour\n{'='*78}")
    for hour in hours_sorted:
        h_cost = raw.get((hour, "hybrid", "cost"), [])
        l_cost = raw.get((hour, "learned", "cost"), [])
        if h_cost and l_cost:
            print(f"  h={hour:>4.0f}:00  learned=Rs{mean(l_cost):7.2f}   "
                  f"hybrid=Rs{mean(h_cost):7.2f}   "
                  f"saving=Rs{mean(l_cost) - mean(h_cost):+7.2f}")

    # same-Ah / completion sanity for the bang-bang-reference-edge claim
    print(f"\n{'='*78}\nCOMPLETION SANITY (hybrid vs reference must deliver same SOC)\n{'='*78}")
    for pol in ("hybrid", "learned", "const_200A"):
        fs = [v for (_, p, m), vals in raw.items() if p == pol and m == "final_soc" for v in vals]
        if fs:
            print(f"  {pol:10s} final_soc mean={mean(fs):.4f}  "
                  f"(must be ~0.900 to compare cost honestly)")
    print("\nIf hybrid final_soc < 0.900 while reference = 0.900, the lower cost is")
    print("LESS ENERGY, not efficiency -- do NOT claim it beats the reference.\n")
    print(f"Wrote {raw_path}, {agg_path}")


if __name__ == "__main__":
    main()