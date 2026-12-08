# =============================================================
# tariff_rule.py -- deterministic tariff-deferral current cap.
#
# CONTEXT: a monolithic SAC agent trained with speed+thermal+tariff reward
# cannot learn tariff deferral without collapsing task completion (it
# trickles at ~4A to dodge the tariff penalty and undercharges to ~0.87
# SOC). Per diagnose_reward.py the reward itself is not the cause -- a
# completed charge scores higher than a trickle -- this is an exploration/
# optimisation failure, not a shaping bug. So we separate concerns: this
# module is a PURE, STATELESS, deterministic rule that caps the charge
# current the (frozen, untouched) DRL agent is allowed to draw; the DRL
# agent still decides everything UNDER that cap (thermal shaping etc.).
#
# COMPLETION IS A HARD CONSTRAINT, COST IS THE SOFT OBJECTIVE: the rule
# computes the latest moment it could still start charging at full current
# and still reach soc_target before the episode horizon ends, and forces
# the cap back to I_MAX once that deadline arrives, regardless of price.
# This is exactly what the monolithic agent failed to do on its own.
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tariff_generator import TariffGenerator  # noqa: E402  (reuse the existing KSERC window -- do not re-encode 09:00-16:00)


def tariff_current_cap(soc, soc_target, hour, time_remaining_h, ctx):
    """Return the MAX charge current [A] the DRL agent may draw this step.

    soc, soc_target   : [-] current / target state of charge
    hour              : [0,24) current hour-of-day (wraps; caller's job to
                         compute this consistently with the env's own
                         start_hour + elapsed-time accounting)
    time_remaining_h  : [h] wall-clock time left in the episode, INCLUDING
                         the step about to be taken
    ctx               : dict with:
        i_max             [A]  hard current ceiling (pack.I_pack_max)
        pack_capacity_Ah  [Ah] pack.Q_pack_Ah -- required, no hardcoded
                          fallback (see env_config.yaml pack.Q_pack_Ah)
        i_defer_low       [A]  optional, default 0.0 (hold, not trickle) --
                          the current used while deferring. NOTE: a nonzero
                          trickle here still draws down headroom during the
                          wait (dSOC/dt = eta_c*I/Q_nom_As is current-linear
                          in this model, so it is NOT negligible just
                          because it's "low") -- e.g. at 80Ah pack capacity,
                          a 10A trickle over a 5h wait alone delivers
                          dSOC=10*5/80=0.625, enough to finish the WHOLE
                          charge before ever reaching the cheap window,
                          silently defeating the deferral. 0.0 exactly
                          matches the "wait, then charge" oracle and is the
                          only choice that doesn't need a magnitude
                          justified against the specific headroom/horizon
                          in play; only raise it above 0 with that math
                          checked for your scenario.
        safety_margin     [-]  optional, default 1.3 -- multiplies the
                          Coulomb-counting ETA before comparing against the
                          deadline, so approximation error or the agent not
                          instantly hitting i_max never strands SOC
    """
    i_max = ctx["i_max"]
    pack_capacity_Ah = ctx["pack_capacity_Ah"]
    i_defer_low = ctx.get("i_defer_low", 0.0)
    safety_margin = ctx.get("safety_margin", 1.3)

    headroom = soc_target - soc
    if headroom <= 0.0:
        # Already at/above target -- nothing left to protect against running
        # out of time, no reason to cap further.
        return i_max

    hour = hour % 24.0
    if TariffGenerator.is_solar_hour(hour):
        # Already cheap: let the DRL agent charge freely, it's the regime we
        # were trying to reach.
        return i_max

    # Coulomb-counting ETA to finish from here at full current. The SOC
    # update in battery_step_fn.m is dSOC/dt = eta_c*I/Q_nom_As -- LINEAR in
    # current and INDEPENDENT of SOC itself (no charge-acceptance taper in
    # this model) -- so this is an exact computation given pack_capacity_Ah,
    # not a rough heuristic. eta_c (~0.99) is omitted: <1% effect, and the
    # safety_margin already covers it.
    eta_at_imax_h = headroom * pack_capacity_Ah / i_max

    # Hours from now until the NEXT solar window opens (reuses
    # TariffGenerator.SOLAR_START_HOUR, not a re-encoded 9.0).
    if hour < TariffGenerator.SOLAR_START_HOUR:
        hours_to_solar = TariffGenerator.SOLAR_START_HOUR - hour
    else:  # hour >= SOLAR_END_HOUR (the is_solar_hour check above already
           # handled the SOLAR_START_HOUR <= hour < SOLAR_END_HOUR case)
        hours_to_solar = (24.0 - hour) + TariffGenerator.SOLAR_START_HOUR

    # DEADLINE CHECK: is there still enough remaining time to (a) wait for
    # solar AND (b) charge to target at I_MAX with margin, before the
    # episode horizon ends? If yes, deferring is safe. If no, completion is
    # non-negotiable -- force I_MAX now regardless of price.
    latest_safe_defer_h = time_remaining_h - eta_at_imax_h * safety_margin
    if hours_to_solar <= latest_safe_defer_h:
        return i_defer_low
    return i_max


# ==============================================================
# SAC-RESCALING HYBRID RULE (regime multiplier + thermal clamp)
# --------------------------------------------------------------
# A DIFFERENT wiring from tariff_current_cap() above: that function CAPS the
# DRL agent's command (binary defer-then-force, via Coulomb-counting
# deadline). This function RESCALES it instead -- the frozen Stage-B SAC
# still decides direction/magnitude every step; the rule only nudges that
# command up in cheap (solar) hours and down in expensive (non-solar) hours,
# with a thermal safety clamp that overrides the rescaling outright. Used by
# HybridController (policies/hybrid_controller.py); tariff_current_cap()
# above is unchanged and still backs RuleCappedConstController's ablation.
# ==============================================================
THERMAL_SAFETY_FRACTION = 0.99  # clamp engages within 1% of the hard limit
# Onset fraction for tariff_scaled_throttle's proportional derate band (added
# alongside THERMAL_SAFETY_FRACTION, which regime_scale_with_thermal_clamp and
# deadline_aware_deferral still use unmodified for their own binary clamps).
# NOTE ON UNITS: both fractions multiply tcell_max IN KELVIN (not the Celsius
# limit value), matching this module's existing convention. So at tcell_max=
# 323.15 K (50 degC), THERMAL_SAFETY_FRACTION*tcell_max = 319.9185 K = 46.77
# degC (NOT 49.5 degC -- 0.99 of an absolute Kelvin value sits much further
# below the Celsius limit than "1% below 50C" would suggest, because of the
# 273.15 K offset). THERMAL_DERATE_ONSET_FRACTION*tcell_max = 318.30275 K =
# 45.15 degC. This preserves tariff_scaled_throttle's existing clamp-engage
# point (46.77 degC) exactly; the derate band below it is ~1.62 degC wide.
#
# CALIBRATION NOTE: an earlier value (0.97 -> 40.31 degC) was tried and
# reverted -- at tier-43 (hot ambient) T_core sits at/above 40.31 degC for
# essentially the WHOLE episode (it's within the tier's normal operating
# range, not a rare excursion near the limit), so that band throttled
# current almost continuously and broke task completion (0% success,
# final SOC 0.876 vs target 0.90, see eval re-run before this value was
# picked). 0.985 keeps the taper confined to the last ~1.6 degC before the
# clamp, which is closer to a rare near-limit event for this tier.
THERMAL_DERATE_ONSET_FRACTION = 0.985  # below this fraction of tcell_max (K): full current allowed


def regime_scale_with_thermal_clamp(i_sac, hour, t_core, ctx):
    """Rescale i_sac (the frozen SAC's own commanded current, amps) by
    tariff regime, then clamp for thermal safety. Order matches the spec
    exactly -- the thermal clamp is computed LAST and overrides the
    multiplier:

      1. multiplier: 1.1x in solar (cheap) hours, 0.8x in non-solar
         (expensive) hours -- TariffGenerator.is_solar_hour, the same
         09:00-16:00 KSERC window used everywhere else in this repo.
      2. hardware ceiling: never command above ctx["i_max"]. (The CC-CV
         voltage clamp itself lives downstream in pack_step_fn.m and is NOT
         duplicated here -- this is just the static action-space ceiling.)
      3. thermal clamp: if t_core is already at/above 99% of the hard
         thermal limit (ctx["tcell_max"], Kelvin, keyed on T_core per
         evcs_params.m / env_config.yaml battery.tcell_max), force I_cmd to
         0 regardless of the multiplier. This is the ONE case charging is
         zeroed mid-episode (the other being soc_target reached, which the
         env's own termination already handles, not this rule).

    i_sac   : [A] current commanded by the frozen SAC this step (unchanged)
    hour    : [0,24) current hour-of-day (wraps)
    t_core  : [K] current CORE temperature (the dual-node hot-spot)
    ctx     : dict with:
        i_max     [A] hard current ceiling (pack.I_pack_max)
        tcell_max [K] hard thermal limit (battery.tcell_max). Optional --
                  defaults to 323.15 K (50 degC), env_config.yaml's current
                  value, since no existing HybridController call site passes
                  it yet; pass ctx["tcell_max"] explicitly if that config
                  value ever changes.
    """
    i_max = ctx["i_max"]
    t_limit = ctx.get("tcell_max", 323.15)

    hour = hour % 24.0
    multiplier = 1.0 if TariffGenerator.is_solar_hour(hour) else 0.8
    i_cmd = multiplier * i_sac

    i_cmd = min(i_cmd, i_max)  # hardware ceiling

    t_safe = THERMAL_SAFETY_FRACTION * t_limit
    if t_core >= t_safe:
        i_cmd = 0.0  # thermal clamp binds -- overrides the multiplier

    return max(i_cmd, 0.0)


# ==============================================================
# DEADLINE/HORIZON-AWARE DEFERRAL RULE
# --------------------------------------------------------------
# A THIRD wiring, replacing regime_scale_with_thermal_clamp() above for
# HybridController (that function is left intact -- nothing currently
# calls it, kept per instruction). The frozen Stage-B SAC still proposes
# i_sac every step; this rule decides whether to actually charge now or
# defer to the solar window, then scales/clamps. Priority order, highest
# first (matches the spec exactly):
#   1. thermal override        -- T_core >= 99% of the hard limit -> 0 A,
#                                  regardless of everything below.
#   2. SOC-at-risk deadline floor -- if waiting any further would make
#                                  soc_target unreachable, charge NOW at
#                                  no less than I_required (the average
#                                  current needed over ALL remaining time).
#   3. deferral                -- non-solar, solar reachable AND still
#                                  feasible to wait (clause 2 says it's
#                                  safe) -> ~0 A, idle until solar opens.
#   4. cheap-hour charging     -- already in the solar window -> 1.0x I_sac.
#   5. fallback                -- expensive, not safely deferrable -> 0.8x
#                                  I_sac (clause 2's floor is layered on
#                                  top of this, not a separate branch).
# Clause 2's feasibility check is the SAME Coulomb-counting identity
# tariff_current_cap() above already uses (dSOC/dt = eta_c*I/Q_nom_As is
# linear in I and SOC-independent in this model -- exact, not a heuristic);
# this function just also exposes it as an explicit I_required floor.
# ==============================================================

def deadline_aware_deferral(i_sac, soc, soc_target, hour, t_core,
                             time_remaining_h, ctx):
    """Return the current [A] to command this step.

    i_sac             : [A] current commanded by the frozen SAC (unchanged)
    soc, soc_target    : [-] current / target state of charge
    hour               : [0,24) current hour-of-day (wraps)
    t_core             : [K] current CORE temperature
    time_remaining_h   : [h] wall-clock time left in the episode, INCLUDING
                         the step about to be taken (no explicit env
                         deadline exists -- this is ctx["episode_steps"]
                         minus steps completed so far, times dt_h; same
                         derivation tariff_current_cap()'s callers already
                         use, not a new env read)
    ctx                : dict with:
        i_max             [A]  hard current ceiling (pack.I_pack_max)
        tcell_max         [K]  hard thermal limit (battery.tcell_max).
                          Optional, defaults to 323.15 K (50 degC).
        pack_capacity_Ah  [Ah] pack.Q_pack_Ah -- required, no fallback
        safety_margin     [-]  optional, default 1.3 (see tariff_current_cap)
    """
    i_max = ctx["i_max"]
    t_limit = ctx.get("tcell_max", 323.15)
    pack_capacity_Ah = ctx["pack_capacity_Ah"]
    safety_margin = ctx.get("safety_margin", 1.3)

    # ---- clause 1: thermal override, always wins ----
    t_safe = THERMAL_SAFETY_FRACTION * t_limit
    if t_core >= t_safe:
        return 0.0

    headroom = soc_target - soc
    if headroom <= 0.0:
        return 0.0  # target already met -- nothing left to charge for

    hour = hour % 24.0
    in_solar = TariffGenerator.is_solar_hour(hour)

    # ---- I_required: minimum AVERAGE current, over ALL remaining time,
    # that still reaches target (exact Coulomb-counting, see module docs) ----
    if time_remaining_h > 0.0:
        i_required = min(headroom * pack_capacity_Ah / time_remaining_h, i_max)
    else:
        i_required = i_max  # no time left -- best effort

    # ---- clause 2/3 shared feasibility check: if we deferred from right
    # now until the next solar window opens, would there still be enough
    # horizon left afterwards to finish AT FULL CURRENT, with margin?
    # Identical identity to tariff_current_cap()'s deadline check. ----
    if in_solar:
        hours_to_solar = 0.0
    elif hour < TariffGenerator.SOLAR_START_HOUR:
        hours_to_solar = TariffGenerator.SOLAR_START_HOUR - hour
    else:
        hours_to_solar = (24.0 - hour) + TariffGenerator.SOLAR_START_HOUR

    eta_at_imax_h = headroom * pack_capacity_Ah / i_max
    feasible_to_defer = (time_remaining_h - hours_to_solar) >= (eta_at_imax_h * safety_margin)

    if in_solar:
        i_cmd = 1.0 * i_sac                    # clause 4: cheap-hour charging
    elif feasible_to_defer:
        i_cmd = 0.0                            # clause 3: defer
    else:
        i_cmd = max(0.8 * i_sac, i_required)   # clause 5 base rate + clause 2 floor

    i_cmd = min(i_cmd, i_max)  # hardware ceiling
    return max(i_cmd, 0.0)


# ==============================================================
# TARIFF-SCALED THROTTLE RULE
# --------------------------------------------------------------
# A FOURTH wiring, replacing deadline_aware_deferral() above for
# HybridController (that function, and the two before it, are left INTACT
# and unused -- kept per instruction for ablation/history). Unlike all
# three prior wirings, this one NEVER idles/defers: the pack always
# charges while soc < soc_target. The frozen Stage-B SAC still proposes
# i_sac every step; this rule only THROTTLES it down in expensive hours,
# floored so the throttle itself can never cause a missed target.
# Priority order, highest first (matches the spec exactly):
#   1. thermal derate     -- PROPORTIONAL, not binary: full current at/below
#                            T_lo=THERMAL_DERATE_ONSET_FRACTION*tcell_max,
#                            linearly taper to 0 A at/above
#                            T_hi=THERMAL_SAFETY_FRACTION*tcell_max. Computed
#                            LAST (as a min() cap on the clause-2/3/4 result)
#                            so it still wins -- derate_factor=0 at/above
#                            T_hi zeroes the command regardless of what the
#                            floor/throttle/ceiling below computed, same hard
#                            safety guarantee as the old binary clamp, just
#                            approached smoothly instead of bang-bang.
#                            REPLACES the old binary clamp (T_core >= 99% of
#                            tcell_max -> hard 0 A): that was non-physical
#                            bang-bang actuation (real contactors/cells can't
#                            slam 150A<->0A every control step) and produced
#                            an observed limit-cycle chatter in evaluation
#                            traces. See THERMAL_DERATE_ONSET_FRACTION above
#                            for the Kelvin-vs-Celsius unit note and the
#                            0.97-vs-0.985 calibration history -- this
#                            preserves the EXACT old clamp-engage point
#                            (46.77 degC at tcell_max=50degC) as T_hi, adding
#                            a ~1.62 degC taper band below it as T_lo.
#   2. SOC-feasibility floor -- I_required, the minimum current needed
#                            over ALL remaining time to still reach
#                            soc_target (same Coulomb-counting identity as
#                            tariff_current_cap()/deadline_aware_deferral()).
#                            The commanded current may never drop below
#                            this from clauses 3-4 alone; clause 1's thermal
#                            derate can still reduce it below the floor near
#                            T_hi -- the thermal ceiling stays absolute.
#   3. tariff throttle    -- solar (cheap) hours -> 1.0x I_sac; non-solar
#                            (expensive) hours -> 0.8x I_sac, with clause
#                            2's floor layered on top (max(), not a
#                            separate branch).
#   4. hardware ceiling   -- never command above ctx["i_max"]. (The CC-CV
#                            voltage clamp itself lives downstream in
#                            pack_step_fn.m and is NOT duplicated here.)
# ==============================================================

def tariff_scaled_throttle(i_sac, soc, soc_target, hour, t_core,
                            time_remaining_h, ctx):
    """Return the current [A] to command this step. Never returns 0 while
    soc < soc_target, except via the clause-1 thermal derate reaching 0 at
    T_hi (see module header above for the proportional-band design).

    i_sac             : [A] current commanded by the frozen SAC (unchanged)
    soc, soc_target    : [-] current / target state of charge
    hour               : [0,24) current hour-of-day (wraps)
    t_core             : [K] current CORE temperature
    time_remaining_h   : [h] wall-clock time left in the episode, INCLUDING
                         the step about to be taken (ctx["episode_steps"]
                         minus steps completed so far, times dt_h -- same
                         derivation the other functions in this module use;
                         no explicit env deadline exists)
    ctx                : dict with:
        i_max             [A]  hard current ceiling (pack.I_pack_max)
        tcell_max         [K]  hard thermal limit (battery.tcell_max).
                          Optional, defaults to 323.15 K (50 degC).
        pack_capacity_Ah  [Ah] pack.Q_pack_Ah -- required, no fallback
    """
    i_max = ctx["i_max"]
    t_limit = ctx.get("tcell_max", 323.15)
    pack_capacity_Ah = ctx["pack_capacity_Ah"]

    headroom = soc_target - soc
    if headroom <= 0.0:
        return 0.0  # target already met -- not an "idle while soc<target" case

    # ---- clause 2: SOC-feasibility floor (exact Coulomb-counting) ----
    if time_remaining_h > 0.0:
        i_required = min(headroom * pack_capacity_Ah / time_remaining_h, i_max)
    else:
        i_required = i_max  # no time left -- best effort

    # ---- clause 3: tariff throttle, floored by clause 2 in both regimes ----
    hour = hour % 24.0
    multiplier = 1.0 if TariffGenerator.is_solar_hour(hour) else 0.8
    i_cmd = max(multiplier * i_sac, i_required)

    # ---- clause 4: hardware ceiling ----
    i_cmd = min(i_cmd, i_max)
    i_cmd = max(i_cmd, 0.0)

    # ---- clause 1: thermal derate, applied LAST so it still overrides
    # clauses 2-4 (a proportional cap, not the old binary one) ----
    t_hi = THERMAL_SAFETY_FRACTION * t_limit
    t_lo = THERMAL_DERATE_ONSET_FRACTION * t_limit
    if t_core <= t_lo:
        derate_factor = 1.0
    elif t_core >= t_hi:
        derate_factor = 0.0
    else:
        derate_factor = (t_hi - t_core) / (t_hi - t_lo)
    i_thermal_cap = derate_factor * i_cmd
    i_cmd = min(i_cmd, i_thermal_cap)

    return i_cmd
