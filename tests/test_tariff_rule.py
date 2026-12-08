# =============================================================
# test_tariff_rule.py -- unit tests for utils/tariff_rule.tariff_current_cap
#
# pytest-discoverable (plain test_*() + assert), but also runnable directly
# with `python tests/test_tariff_rule.py` without pytest installed (no
# pytest dependency exists elsewhere in this repo's self-tests).
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from tariff_rule import (  # noqa: E402
    tariff_current_cap, regime_scale_with_thermal_clamp, deadline_aware_deferral,
    tariff_scaled_throttle, THERMAL_SAFETY_FRACTION, THERMAL_DERATE_ONSET_FRACTION,
)

CTX = {
    "i_max": 200.0,
    "pack_capacity_Ah": 80.0,   # mirrors env_config.yaml pack.Q_pack_Ah
    "i_defer_low": 10.0,
    "safety_margin": 1.3,
}

HYBRID_CTX = {
    "i_max": 200.0,
    "tcell_max": 323.15,   # mirrors env_config.yaml battery.tcell_max (50 degC)
}
T_SAFE = THERMAL_SAFETY_FRACTION * HYBRID_CTX["tcell_max"]   # 319.9185 K -- the clamp threshold

DEFER_CTX = {
    "i_max": 200.0,
    "tcell_max": 323.15,
    "pack_capacity_Ah": 80.0,   # mirrors env_config.yaml pack.Q_pack_Ah
    "safety_margin": 1.3,
}


def test_cheap_hour_returns_i_max():
    """Already in the solar window -> charge freely, no reason to defer."""
    cap = tariff_current_cap(soc=0.50, soc_target=0.90, hour=10.0,
                              time_remaining_h=8.0, ctx=CTX)
    assert cap == CTX["i_max"]


def test_expensive_with_time_defers():
    """Expensive now, but plenty of horizon left to wait for solar AND
    still finish at full current afterwards -> low (trickle) cap."""
    cap = tariff_current_cap(soc=0.50, soc_target=0.90, hour=6.0,
                              time_remaining_h=8.0, ctx=CTX)
    assert cap == CTX["i_defer_low"]


def test_expensive_past_deadline_forces_i_max():
    """Expensive now, and NOT enough horizon left to wait for solar and
    still finish -> completion forced, cap snaps back to I_MAX regardless
    of price. This is the exact failure mode the hybrid design must avoid."""
    # hour=6 -> 3h to solar; only 2h of horizon left at all, so waiting
    # alone would already blow the budget before any charging happens.
    cap = tariff_current_cap(soc=0.50, soc_target=0.90, hour=6.0,
                              time_remaining_h=2.0, ctx=CTX)
    assert cap == CTX["i_max"]


def test_near_target_with_time_can_still_defer():
    """Tiny headroom + abundant time left -> still safe to defer (cap does
    NOT force I_MAX just because we're close to target; it forces I_MAX
    only when the CLOCK, not the SOC gap, demands it)."""
    cap = tariff_current_cap(soc=0.88, soc_target=0.90, hour=4.0,
                              time_remaining_h=8.0, ctx=CTX)
    assert cap == CTX["i_defer_low"]


def test_near_target_but_deadline_does_not_strand_soc():
    """Tiny headroom but the clock has nearly run out -> must still force
    I_MAX. Proves the rule never strands SOC just because the gap looked
    small; the deadline check, not the gap size, governs."""
    cap = tariff_current_cap(soc=0.88, soc_target=0.90, hour=4.0,
                              time_remaining_h=0.05, ctx=CTX)
    assert cap == CTX["i_max"]


def test_already_at_target_returns_i_max():
    """headroom <= 0 -> nothing left to protect, returns I_MAX (a no-op
    cap; the episode would already have terminated in evcs_env.py)."""
    cap = tariff_current_cap(soc=0.95, soc_target=0.90, hour=4.0,
                              time_remaining_h=8.0, ctx=CTX)
    assert cap == CTX["i_max"]


def test_deadline_boundary_matches_manual_eta():
    """Cross-check the deadline arithmetic directly: at hour=6 (3h to
    solar), with headroom=0.40 the exact ETA at I_MAX is
    headroom*capacity/i_max = 0.40*80/200 = 0.16h, so the margin-scaled ETA
    is 0.16*1.3 = 0.208h. time_remaining_h = hours_to_solar + eta*margin
    should sit right at the defer/force boundary."""
    hours_to_solar = 3.0
    eta_scaled = 0.40 * CTX["pack_capacity_Ah"] / CTX["i_max"] * CTX["safety_margin"]
    boundary = hours_to_solar + eta_scaled
    cap_just_enough = tariff_current_cap(soc=0.50, soc_target=0.90, hour=6.0,
                                          time_remaining_h=boundary + 0.01, ctx=CTX)
    cap_just_short = tariff_current_cap(soc=0.50, soc_target=0.90, hour=6.0,
                                         time_remaining_h=boundary - 0.01, ctx=CTX)
    assert cap_just_enough == CTX["i_defer_low"]
    assert cap_just_short == CTX["i_max"]


# ----------------------------------------------------------
# regime_scale_with_thermal_clamp -- HybridController's SAC-rescaling rule
# (1.1x solar / 0.8x non-solar, thermal clamp overrides everything)
# ----------------------------------------------------------

def test_solar_regime_scales_by_1_0x_when_thermally_unconstrained():
    """Solar hour, T_core well below the 1% margin -> I_cmd == 1.0*I_sac,
    the multiplier stands unmodified."""
    i_sac = 100.0
    cmd = regime_scale_with_thermal_clamp(i_sac=i_sac, hour=10.0, t_core=300.0,
                                           ctx=HYBRID_CTX)
    assert cmd == 1.0 * i_sac


def test_nonsolar_regime_scales_by_0_8x_when_thermally_unconstrained():
    """Non-solar hour, T_core well below the 1% margin -> I_cmd ==
    0.8*I_sac."""
    i_sac = 100.0
    cmd = regime_scale_with_thermal_clamp(i_sac=i_sac, hour=6.0, t_core=300.0,
                                           ctx=HYBRID_CTX)
    assert cmd == 0.8 * i_sac


def test_thermal_clamp_overrides_multiplier_when_margin_violated():
    """T_core at/above 99% of tcell_max -> clamp forces I_cmd to 0
    regardless of regime -- 'the clamp wins', even in the cheap solar hour
    where the multiplier would otherwise boost current upward."""
    i_sac = 150.0
    cmd_solar = regime_scale_with_thermal_clamp(i_sac=i_sac, hour=10.0,
                                                 t_core=T_SAFE, ctx=HYBRID_CTX)
    cmd_nonsolar = regime_scale_with_thermal_clamp(i_sac=i_sac, hour=6.0,
                                                     t_core=T_SAFE + 1.0,
                                                     ctx=HYBRID_CTX)
    assert cmd_solar == 0.0
    assert cmd_nonsolar == 0.0


def test_thermal_clamp_just_below_margin_does_not_engage():
    """T_core just under the 1% margin -> multiplier still stands (proves
    the clamp threshold is exact, not overly conservative)."""
    i_sac = 100.0
    cmd = regime_scale_with_thermal_clamp(i_sac=i_sac, hour=10.0,
                                           t_core=T_SAFE - 0.5, ctx=HYBRID_CTX)
    assert cmd == 1.0 * i_sac


def test_regime_scale_respects_hardware_ceiling():
    """An I_sac above i_max -> capped at i_max, not above it, even though
    T_core is thermally safe."""
    i_sac = 210.0
    cmd = regime_scale_with_thermal_clamp(i_sac=i_sac, hour=10.0, t_core=300.0,
                                           ctx=HYBRID_CTX)
    assert cmd == HYBRID_CTX["i_max"]


# ----------------------------------------------------------
# deadline_aware_deferral -- HybridController's current wiring: decide
# whether to charge now or defer to the solar window, then scale/clamp.
# Scenario numbers below mirror the eval CLI's own horizon: episode_steps
# 480 @ dt_seconds 60 => time_remaining_h starts at 8.0h.
# ----------------------------------------------------------

def test_thermal_override_wins_over_everything():
    """T_core at/above 99% of tcell_max -> 0 A, regardless of regime,
    feasibility, or how much headroom is left -- clause 1 beats clauses 2-5."""
    cmd = deadline_aware_deferral(i_sac=150.0, soc=0.50, soc_target=0.90,
                                   hour=10.0, t_core=T_SAFE,
                                   time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == 0.0


def test_deferral_triggers_when_solar_reachable_and_feasible():
    """43C-tier eval scenario, start_hour=06:00: non-solar now, 3h to
    solar, 8h total horizon -- waiting is safe (eta_at_imax*margin=0.208h
    << the 5h of slack after waiting) -> defer, ~0 A."""
    cmd = deadline_aware_deferral(i_sac=150.0, soc=0.50, soc_target=0.90,
                                   hour=6.0, t_core=300.0,
                                   time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == 0.0


def test_deferral_skipped_when_waiting_would_miss_target():
    """43C-tier eval scenario, start_hour=19:00: non-solar now, solar is
    14h away but only 8h of horizon remain -> the window is unreachable,
    so deferral is skipped (feasibility override) and it charges now."""
    cmd = deadline_aware_deferral(i_sac=150.0, soc=0.50, soc_target=0.90,
                                   hour=19.0, t_core=300.0,
                                   time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == 0.8 * 150.0


def test_cheap_hour_charges_at_1_0x():
    """Already in the solar window -> 1.0*I_sac, no deferral decision
    needed."""
    cmd = deadline_aware_deferral(i_sac=120.0, soc=0.50, soc_target=0.90,
                                   hour=10.0, t_core=300.0,
                                   time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == 1.0 * 120.0


def test_expensive_nondeferrable_charges_at_0_8x():
    """Expensive now and not safely deferrable (very little horizon left
    relative to hours-to-solar) -> 0.8*I_sac, floor not binding."""
    cmd = deadline_aware_deferral(i_sac=100.0, soc=0.50, soc_target=0.90,
                                   hour=6.0, t_core=300.0,
                                   time_remaining_h=0.5, ctx=DEFER_CTX)
    assert cmd == 0.8 * 100.0


def test_deadline_floor_binds_when_sac_undercommits():
    """Same non-deferrable scenario, but I_sac is low enough that 0.8x
    would undershoot I_required -- the clause-2 floor takes over and the
    result is I_required, not 0.8*I_sac (proves 'no less than I_required')."""
    i_required = 0.40 * DEFER_CTX["pack_capacity_Ah"] / 0.5  # 64.0 A
    cmd = deadline_aware_deferral(i_sac=50.0, soc=0.50, soc_target=0.90,
                                   hour=6.0, t_core=300.0,
                                   time_remaining_h=0.5, ctx=DEFER_CTX)
    assert 0.8 * 50.0 < i_required
    assert cmd == i_required


def test_soc_target_reached_returns_zero():
    """soc already >= soc_target -> 0 A, even in the solar window where
    clause 4 would otherwise charge freely."""
    cmd = deadline_aware_deferral(i_sac=120.0, soc=0.95, soc_target=0.90,
                                   hour=10.0, t_core=300.0,
                                   time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == 0.0


# ----------------------------------------------------------
# tariff_scaled_throttle -- HybridController's current wiring: NEVER
# idles/defers while soc < soc_target; only throttles the SAC's current
# down in expensive hours, floored at I_required so the throttle itself
# can never cause a missed target. Reuses DEFER_CTX (same shape: i_max,
# tcell_max, pack_capacity_Ah; safety_margin is simply unused here).
# ----------------------------------------------------------

def test_throttle_solar_charges_at_1_0x():
    """Solar hour, floor not binding -> I_cmd == 1.0*I_sac."""
    cmd = tariff_scaled_throttle(i_sac=100.0, soc=0.50, soc_target=0.90,
                                  hour=10.0, t_core=300.0,
                                  time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == 1.0 * 100.0


def test_throttle_nonsolar_charges_at_0_8x_when_floor_not_binding():
    """Non-solar hour, floor not binding -> I_cmd == 0.8*I_sac."""
    cmd = tariff_scaled_throttle(i_sac=100.0, soc=0.50, soc_target=0.90,
                                  hour=6.0, t_core=300.0,
                                  time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == 0.8 * 100.0


def test_throttle_nonsolar_floor_binds_when_sac_undercommits():
    """Non-solar hour, but 0.8*I_sac would undershoot I_required -- the
    clause-2 floor takes over: 'non-solar 0.8x floored at I_required'."""
    i_required = 0.40 * DEFER_CTX["pack_capacity_Ah"] / 0.5  # 64.0 A
    cmd = tariff_scaled_throttle(i_sac=50.0, soc=0.50, soc_target=0.90,
                                  hour=6.0, t_core=300.0,
                                  time_remaining_h=0.5, ctx=DEFER_CTX)
    assert 0.8 * 50.0 < i_required
    assert cmd == i_required


T_DERATE_LO = THERMAL_DERATE_ONSET_FRACTION * HYBRID_CTX["tcell_max"]  # 318.30275 K -- full current at/below this


def test_throttle_thermal_derate_zero_at_or_above_t_hi():
    """T_core at/above T_hi (99% of tcell_max) -> 0 A regardless of regime or
    headroom -- the derate factor hits 0 and clause 1 still beats clauses
    2-4 in both solar and non-solar, same hard guarantee as the old binary
    clamp."""
    cmd_solar = tariff_scaled_throttle(i_sac=150.0, soc=0.50, soc_target=0.90,
                                        hour=10.0, t_core=T_SAFE, time_remaining_h=8.0,
                                        ctx=DEFER_CTX)
    cmd_nonsolar = tariff_scaled_throttle(i_sac=150.0, soc=0.50, soc_target=0.90,
                                           hour=6.0, t_core=T_SAFE + 1.0,
                                           time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd_solar == 0.0
    assert cmd_nonsolar == 0.0


def test_throttle_thermal_derate_full_at_or_below_t_lo():
    """T_core at/below T_lo (97% of tcell_max) -> derate factor is 1.0, so
    the command is whatever clauses 2-4 would have produced unmodified
    (no thermal reduction at all in this regime)."""
    cmd_at_lo = tariff_scaled_throttle(i_sac=100.0, soc=0.50, soc_target=0.90,
                                        hour=10.0, t_core=T_DERATE_LO,
                                        time_remaining_h=8.0, ctx=DEFER_CTX)
    cmd_below_lo = tariff_scaled_throttle(i_sac=100.0, soc=0.50, soc_target=0.90,
                                           hour=10.0, t_core=T_DERATE_LO - 5.0,
                                           time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd_at_lo == 1.0 * 100.0
    assert cmd_below_lo == 1.0 * 100.0


def test_throttle_thermal_derate_strictly_decreasing_inside_band():
    """T_core strictly inside (T_lo, T_hi) -> a strictly-decreasing
    intermediate current as T_core rises through the band, proving the
    taper is proportional (not a second binary step). Offsets are
    FRACTIONS of the band width (not a fixed +-1.0 degC) so this still
    holds regardless of how narrow/wide T_hi-T_lo is calibrated to."""
    band = T_SAFE - T_DERATE_LO
    t_quarter = T_DERATE_LO + 0.25 * band
    t_half = T_DERATE_LO + 0.50 * band
    t_three_quarter = T_DERATE_LO + 0.75 * band
    cmds = [
        tariff_scaled_throttle(i_sac=100.0, soc=0.50, soc_target=0.90, hour=10.0,
                                t_core=t, time_remaining_h=8.0, ctx=DEFER_CTX)
        for t in (t_quarter, t_half, t_three_quarter)
    ]
    assert 0.0 < cmds[2] < cmds[1] < cmds[0] < 100.0


def test_throttle_floor_prevents_drop_to_zero():
    """Even if the SAC proposes EXACTLY 0 A, the I_required floor still
    forces nonzero current while soc < soc_target -- the throttle alone
    (multiplier * 0 == 0) can never zero the command."""
    cmd = tariff_scaled_throttle(i_sac=0.0, soc=0.50, soc_target=0.90,
                                  hour=6.0, t_core=300.0,
                                  time_remaining_h=8.0, ctx=DEFER_CTX)
    i_required = 0.40 * DEFER_CTX["pack_capacity_Ah"] / 8.0  # 4.0 A
    assert cmd == i_required
    assert cmd > 0.0


def test_throttle_never_idles_while_soc_below_target():
    """Sweep solar and non-solar hours, thermally unconstrained -- the
    commanded current is NEVER 0 while soc < soc_target (the headline
    behaviour change from the prior deferral rule, which idled on purpose)."""
    for hour in (2.0, 6.0, 10.0, 14.0, 19.0, 23.0):
        cmd = tariff_scaled_throttle(i_sac=120.0, soc=0.50, soc_target=0.90,
                                      hour=hour, t_core=300.0,
                                      time_remaining_h=8.0, ctx=DEFER_CTX)
        assert cmd > 0.0, f"idled at hour={hour}"


def test_throttle_respects_hardware_ceiling():
    """An I_sac above i_max -> capped at i_max, not above it."""
    cmd = tariff_scaled_throttle(i_sac=210.0, soc=0.50, soc_target=0.90,
                                  hour=10.0, t_core=300.0,
                                  time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == DEFER_CTX["i_max"]


def test_throttle_target_reached_returns_zero():
    """soc already >= soc_target -> 0 A (not an 'idle while soc<target'
    case -- there is nothing left to charge for)."""
    cmd = tariff_scaled_throttle(i_sac=120.0, soc=0.95, soc_target=0.90,
                                  hour=10.0, t_core=300.0,
                                  time_remaining_h=8.0, ctx=DEFER_CTX)
    assert cmd == 0.0


_TESTS = [
    test_cheap_hour_returns_i_max,
    test_expensive_with_time_defers,
    test_expensive_past_deadline_forces_i_max,
    test_near_target_with_time_can_still_defer,
    test_near_target_but_deadline_does_not_strand_soc,
    test_already_at_target_returns_i_max,
    test_deadline_boundary_matches_manual_eta,
    test_solar_regime_scales_by_1_0x_when_thermally_unconstrained,
    test_nonsolar_regime_scales_by_0_8x_when_thermally_unconstrained,
    test_thermal_clamp_overrides_multiplier_when_margin_violated,
    test_thermal_clamp_just_below_margin_does_not_engage,
    test_regime_scale_respects_hardware_ceiling,
    test_thermal_override_wins_over_everything,
    test_deferral_triggers_when_solar_reachable_and_feasible,
    test_deferral_skipped_when_waiting_would_miss_target,
    test_cheap_hour_charges_at_1_0x,
    test_expensive_nondeferrable_charges_at_0_8x,
    test_deadline_floor_binds_when_sac_undercommits,
    test_soc_target_reached_returns_zero,
    test_throttle_solar_charges_at_1_0x,
    test_throttle_nonsolar_charges_at_0_8x_when_floor_not_binding,
    test_throttle_nonsolar_floor_binds_when_sac_undercommits,
    test_throttle_thermal_derate_zero_at_or_above_t_hi,
    test_throttle_thermal_derate_full_at_or_below_t_lo,
    test_throttle_thermal_derate_strictly_decreasing_inside_band,
    test_throttle_floor_prevents_drop_to_zero,
    test_throttle_never_idles_while_soc_below_target,
    test_throttle_respects_hardware_ceiling,
    test_throttle_target_reached_returns_zero,
]

if __name__ == "__main__":
    failures = 0
    for t in _TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(_TESTS) - failures}/{len(_TESTS)} passed")
    sys.exit(1 if failures else 0)
