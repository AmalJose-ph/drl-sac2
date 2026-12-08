#!/usr/bin/env python3
# =============================================================
# check_physics.py -- Task 5: physics sanity checks (VERIFY, do not fix).
# Writes one-line PASS/FAIL per check to results/physics_check.txt.
# Does not edit matlab/*.m or config thermal/ECM/tariff params -- if any
# check fails, that's reported, not silently patched.
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/ (for bare "import evaluate")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (for "policies.*")
import evaluate as ev  # noqa: E402
from policies.hybrid_controller import HybridController  # noqa: E402

MODEL = "models/sac_evcs_20260623_100650_rc_B_thermal_final"


def main():
    cfg = ev.apply_overrides(ev.load_config(ev.CONFIG_PATH), 480, 0.50, 43, dt_seconds=60)
    soc_target = cfg["battery"]["soc_target"]
    soc_init = cfg["battery"]["soc_init"]
    i_max = cfg["pack"]["I_pack_max"]
    Q_pack_Ah = cfg["pack"]["Q_pack_Ah"]
    Np = cfg["pack"]["Np"]
    Ns = cfg["pack"]["Ns"]
    results = []

    # ---- Check A1: utils/tariff_rule.py unit tests (includes the exact
    # ETA-boundary arithmetic test) ----
    test_proc = subprocess.run([sys.executable, "tests/test_tariff_rule.py"],
                                capture_output=True, text=True)
    check_a1 = test_proc.returncode == 0
    results.append((f"tests/test_tariff_rule.py exits 0 (7 unit tests incl. exact ETA-boundary "
                     f"arithmetic): {test_proc.stdout.strip().splitlines()[-1] if test_proc.stdout else 'no output'}",
                     check_a1))

    # ---- Check A2: Q_pack_Ah applies the Np (2P) factor exactly ONCE, and
    # it cancels out of the pack-Ah/pack-A ETA ratio back to the cell-level
    # ETA -- i.e. NOT double-applied. evcs_params.m's current Q_nom_Ah is
    # 40.0 (hand-verified directly against the live .m file before writing
    # config/env_config.yaml's Q_pack_Ah mirror).
    Q_nom_Ah_cell = 40.0
    expected_pack_ah = Np * Q_nom_Ah_cell
    check_a2 = abs(Q_pack_Ah - expected_pack_ah) < 1e-9
    results.append((f"Q_pack_Ah applies Np exactly once: {Q_pack_Ah} == "
                     f"Np({Np}) * Q_nom_Ah_cell({Q_nom_Ah_cell}) = {expected_pack_ah}", check_a2))

    headroom = 0.40
    eta_pack_h = headroom * Q_pack_Ah / i_max
    i_charge_max_cell = i_max / Np
    eta_cell_h = headroom * Q_nom_Ah_cell / i_charge_max_cell
    check_a3 = abs(eta_pack_h - eta_cell_h) < 1e-9
    results.append((f"ETA via pack-Ah/pack-A ({eta_pack_h:.4f}h) == ETA via "
                     f"cell-Ah/cell-A ({eta_cell_h:.4f}h): Np cancels (not double-applied)", check_a3))

    # ---- Check B: E(kWh) cross-check against a flat-OCV Ah*V estimate.
    # Real E(kWh) should sit ABOVE the flat-OCV estimate (IR drop adds to
    # delivered energy for the same Ah) by a modest, not absurd, premium.
    v_nom = Ns * 3.30   # matches evcs_params.m P.pack.V_pack_nom = Ns*3.30
    delta_soc = soc_target - soc_init
    ah_delivered_nominal = delta_soc * Q_pack_Ah
    e_kwh_flat_estimate = ah_delivered_nominal * v_nom / 1000.0
    # observed E(kWh), all 6 policies, h=4, tier 43 (results/sweep_43.csv)
    observed_e_kwh = [12.44, 12.16, 12.14, 12.49, 11.92, 12.03]
    lo, hi = e_kwh_flat_estimate, e_kwh_flat_estimate * 1.20
    check_b = all(lo <= e <= hi for e in observed_e_kwh)
    results.append((f"E(kWh) observed {observed_e_kwh} within [{lo:.2f},{hi:.2f}] kWh "
                     f"(flat-OCV estimate {e_kwh_flat_estimate:.2f} kWh + 0-20% IR-drop premium)",
                     check_b))

    # ---- Check C: Ah delivered matches within 1% between hybrid and the
    # bang-bang solar-shifting reference (NOT "oracle" -- see Task 5 relabel
    # in evaluate.py) -- required before the Rs60.77 < Rs62.40 cost claim is
    # honest (lower cost for LESS Ah is not an efficiency win).
    env = ev.EVChargingEnv(config=cfg)
    try:
        from stable_baselines3 import SAC
        model = SAC.load(MODEL)
        ctx = {"i_max": i_max, "soc_target": soc_target,
               "dt_seconds": cfg["simulation"]["dt_seconds"],
               "episode_steps": cfg["simulation"]["episode_steps"],
               "pack_capacity_Ah": Q_pack_Ah}
        hybrid_ctrl = HybridController(model, ctx, debug_steps=0)
        bangbang_pol = ev.make_delay_to_solar_policy(i_max)
        dt_h = cfg["simulation"]["dt_seconds"] / 3600.0
        t_limit = cfg["battery"]["tcell_max"]

        with ev.forced_start_hour(6.0):
            np.random.seed(11)
            r_hybrid = ev.run_episode(env, lambda obs, info: hybrid_ctrl.predict(obs, info=info),
                                       soc_target, dt_h=dt_h, tcell_max_K=t_limit)
            np.random.seed(11)
            r_bb = ev.run_episode(env, bangbang_pol, soc_target, dt_h=dt_h, tcell_max_K=t_limit)
    finally:
        env.close()

    ah_hybrid = (r_hybrid["final_soc"] - soc_init) * Q_pack_Ah
    ah_bb = (r_bb["final_soc"] - soc_init) * Q_pack_Ah
    ah_diff_pct = abs(ah_hybrid - ah_bb) / ah_bb * 100.0 if ah_bb else float("nan")
    check_c = ah_diff_pct <= 1.0
    results.append((f"Ah delivered: hybrid={ah_hybrid:.3f}Ah (final_soc={r_hybrid['final_soc']:.4f}) "
                     f"vs bang-bang reference={ah_bb:.3f}Ah (final_soc={r_bb['final_soc']:.4f}), "
                     f"diff={ah_diff_pct:.2f}% (assert <=1%)", check_c))

    cost_hybrid, cost_bb = r_hybrid["cost_rs"], r_bb["cost_rs"]
    honest = check_c
    results.append((f"Cost comparison hybrid=Rs{cost_hybrid:.2f} vs bang-bang reference=Rs{cost_bb:.2f} is "
                     f"{'HONEST to compare (Ah matched within 1%)' if honest else 'NOT HONEST -- Ah mismatch, do not compare cost directly'}",
                     honest))

    os.makedirs("results", exist_ok=True)
    lines = []
    for desc, ok in results:
        line = f"{'PASS' if ok else 'FAIL'}: {desc}"
        lines.append(line)
        print(line)
    with open("results/physics_check.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nWrote results/physics_check.txt")


if __name__ == "__main__":
    main()
