# =============================================================
# hybrid_controller.py -- wraps a FROZEN SAC model so a deterministic
# rule (utils/tariff_rule.py) sits beneath it.
#
# Wiring 'D' (HybridController): a tariff-scaled THROTTLE rule -- the pack
# ALWAYS charges while soc < soc_target (never idles/defers to wait for a
# cheap hour). The frozen Stage-B SAC still proposes the base current
# every step; the rule only throttles it down in expensive hours, floored
# so the throttle itself can never cause a missed target. See
# tariff_rule.tariff_scaled_throttle for the exact 4-clause priority order
# (thermal override > SOC-feasibility floor > tariff throttle (1.0x solar
# / 0.8x non-solar) > hardware ceiling). The DRL model is never retrained
# or modified here -- this file only ever calls model.predict(), never
# model.learn() / model.set_parameters() etc.
#
# tariff_current_cap(), regime_scale_with_thermal_clamp(), and
# deadline_aware_deferral() (the three prior wirings) are left INTACT and
# unused by HybridController now -- tariff_current_cap() still backs
# RuleCappedConstController's Task-4 ablation below; the other two are
# kept per instruction even though nothing currently calls them.
#
# UNITS: evcs_env.py's action_space is RAW PACK AMPS, Box(0, I_pack_max)
# (see env/evcs_env.py step(): `i_pack = clip(action[0], I_pack_min,
# I_pack_max)`) -- NOT normalised. tariff_rule's functions also return amps.
# So all the min()/clip() below are same-units, no rescaling-of-units
# needed. (Verified directly against evcs_env.py before writing this --
# flagged explicitly since a units mismatch would silently disable the cap.)
#
# EPISODE TIME TRACKING: evcs_env.py's per-step info dict carries a boolean
# `solar_hour` but not the raw hour-of-day or start_hour after the first
# call (only reset()'s info has `start_hour`, and only with `step: 0`), nor
# any steps-remaining/deadline field at all (confirmed by reading
# evcs_env.py's reset()/step() before writing this rule -- there is no
# explicit deadline in the env, only the episode step cap already passed
# in via ctx["episode_steps"]). Rather than touch evcs_env.py to expose
# more, this controller tracks the elapsed step count itself and
# recomputes the hour AND remaining horizon with the SAME formulas
# evcs_env.py / RuleCappedConstController already use (start_hour +
# completed_steps*dt_seconds/3600; (episode_steps - completed_steps)*dt_h),
# re-synced from `info["start_hour"]` every time info["step"] == 0 (i.e.
# every fresh episode, however many times this controller instance is
# reused across episodes by evaluate.py).
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from tariff_rule import tariff_current_cap, tariff_scaled_throttle  # noqa: E402


class HybridController:
    """Drop-in for this repo's eval-harness policy convention,
    `pol(obs, info) -> action`, used as `hybrid(obs, info): return
    controller.predict(obs, info)` in evaluate.py's policies dict. The
    .predict(obs, info=None, deterministic=True) signature loosely mirrors
    SB3's model.predict() (same `deterministic` kwarg, same `(action, None)`
    -- callers that need the underlying SAC action without a cap can still
    use self.model.predict() directly), extended with an `info` parameter
    because the cap genuinely needs (soc, hour, time_remaining) that only
    the env's info dict carries -- this harness never calls policies with
    obs alone, so that extension is harmless.
    """

    def __init__(self, sac_model, ctx, debug_steps=5):
        self.model = sac_model
        self.ctx = ctx
        self._start_hour = 0.0
        self._completed_steps = 0
        self._debug_steps_left = debug_steps

    def predict(self, obs, info=None, deterministic=True):
        action, _ = self.model.predict(obs, deterministic=deterministic)
        i_sac = float(np.clip(action[0], 0.0, self.ctx["i_max"]))

        if info is None:
            # No info available (e.g. called outside this repo's eval
            # harness) -- can't safely compute hour/T_core without it, so
            # pass the raw DRL action through unscaled.
            return action

        if info.get("step", 0) == 0:
            # Fresh episode (reset()'s info; re-synced every time this
            # controller instance is reused for a new episode).
            self._start_hour = info.get("start_hour", 0.0)
            self._completed_steps = 0

        dt_h = self.ctx["dt_seconds"] / 3600.0
        hour = (self._start_hour + self._completed_steps * dt_h) % 24.0
        time_remaining_h = (self.ctx["episode_steps"] - self._completed_steps) * dt_h
        t_core = info.get("t_core", 0.0)
        soc = info.get("soc", 0.0)

        final_A = tariff_scaled_throttle(
            i_sac=i_sac, soc=soc, soc_target=self.ctx["soc_target"],
            hour=hour, t_core=t_core, time_remaining_h=time_remaining_h,
            ctx=self.ctx,
        )

        if self._debug_steps_left > 0:
            print(f"[hybrid debug] hour={hour:5.2f} t_core={t_core:7.2f}K "
                  f"soc={soc:.3f} i_sac={i_sac:7.2f} final_A={final_A:7.2f}")
            self._debug_steps_left -= 1

        self._completed_steps += 1
        return np.array([final_A], dtype=np.float32)


class RuleCappedConstController:
    """Task 4 ablation: the SAME deterministic cap as HybridController, but
    the proposed current underneath is a FLAT CONSTANT instead of a frozen
    SAC model's output -- i.e. "does the SAC earn its place under the cap,
    or would a naive constant current do just as well?" Deliberately a
    separate class (not a HybridController subclass/refactor) so the
    already-validated HybridController is untouched by this addition --
    safe to add even while another process is mid-sweep using it."""

    def __init__(self, flat_current_A, ctx):
        self.flat_current_A = float(flat_current_A)
        self.ctx = ctx
        self._start_hour = 0.0
        self._completed_steps = 0

    def predict(self, obs, info=None, deterministic=True):
        proposed_A = min(self.flat_current_A, self.ctx["i_max"])

        if info is None:
            return np.array([proposed_A], dtype=np.float32)

        if info.get("step", 0) == 0:
            self._start_hour = info.get("start_hour", 0.0)
            self._completed_steps = 0

        dt_h = self.ctx["dt_seconds"] / 3600.0
        hour = (self._start_hour + self._completed_steps * dt_h) % 24.0
        time_remaining_h = (self.ctx["episode_steps"] - self._completed_steps) * dt_h

        cap_A = tariff_current_cap(
            soc=info.get("soc", 0.0),
            soc_target=self.ctx["soc_target"],
            hour=hour,
            time_remaining_h=time_remaining_h,
            ctx=self.ctx,
        )
        final_A = min(proposed_A, cap_A)

        self._completed_steps += 1
        return np.array([final_A], dtype=np.float32)
