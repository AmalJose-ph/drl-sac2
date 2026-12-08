# =============================================================
# reward.py -- Thermal-, tariff-, and health-aware reward for the
# EVCS-DRL SAC agent.
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================
#
# CONTRACT (called by evcs_env.EVChargingEnv)
# -------------------------------------------
#   r = ThermalTariffReward(config)
#   r.reset_milestones(initial_soc=<float>)          # once per episode reset
#   reward, info = r.compute(
#       soc, tcell, v_pack, p_pack_kw, q_fade,
#       tariff_rs_per_kwh, terminated, i_cell)        # once per env.step()
#
#   NOTE: `tcell` is the CORE temperature (T_core) -- the env passes the
#   internal hot-spot after the dual-node upgrade, since thermal safety
#   must key on the hottest node, not the surface.
#
# REWARD STRUCTURE (four weighted terms + terminal events)
# --------------------------------------------------------
#   r = w_speed*r_speed + w_thermal*r_thermal
#       + w_tariff*r_tariff + w_degradation*r_degradation
#       + terminal bonuses/penalties
#
#   r_speed       : + per-step SOC progress toward the target (encourages
#                   charging quickly); + milestone bonuses; + large terminal
#                   bonus on reaching soc_target.
#   r_thermal     : 0 below a soft warning temperature, then a smooth
#                   quadratic penalty rising to the hard limit; large
#                   one-off penalty on thermal runaway (keys on T_core).
#   r_tariff      : - energy cost this step = P_pack[kW] * dt[h] * tariff
#                   [Rs/kWh]; the agent pays more during non-solar hours,
#                   so it learns to shift draw into the cheap solar window
#                   when thermal/SOC constraints allow.
#   r_degradation : - the Qfade INCREMENT this step (health-aware). Uses the
#                   per-step delta, not cumulative Qfade, so it is a proper
#                   per-step cost and does not double-count.
#
# All four raw terms are placed on roughly comparable scales BEFORE the
# config weights are applied, so the weights in env_config.yaml
# (speed/thermal/tariff/degradation) behave as intuitive relative
# importances. Tune the weights, not the internal scales, for experiments.

import numpy as np


class ThermalTariffReward:
    def __init__(self, config: dict):
        self.config = config
        bat   = config["battery"]
        sim   = config["simulation"]
        rwd   = config.get("reward", {})
        w     = rwd.get("weights", {})

        # ---- weights (from env_config.yaml reward.weights) ----
        self.w_speed       = float(w.get("speed",       1.0))
        self.w_thermal     = float(w.get("thermal",     1.0))
        self.w_tariff      = float(w.get("tariff",      1.0))
        self.w_degradation = float(w.get("degradation", 1.0))

        # ---- task constants ----
        self.soc_target = float(bat["soc_target"])
        self.dt_h       = float(sim["dt_seconds"]) / 3600.0   # step length in hours
        self.tcell_max  = float(bat["tcell_max"])             # hard limit [K], on T_core
        # soft warning threshold: from config if present, else 5 K below limit
        self.tcell_warn = float(bat.get("tcell_warn", self.tcell_max - 5.0))

        # ---- shaping params (overridable via reward block in config) ----
        shaping = rwd.get("shaping", {})
        self.speed_scale        = float(shaping.get("speed_scale",       100.0))
        self.success_bonus      = float(shaping.get("success_bonus",      50.0))
        self.runaway_penalty    = float(shaping.get("runaway_penalty",   100.0))
        self.thermal_scale      = float(shaping.get("thermal_scale",      10.0))
        self.tariff_scale       = float(shaping.get("tariff_scale",        1.0))
        self.degradation_scale  = float(shaping.get("degradation_scale", 1.0e3))
        # milestone SOC fractions that grant a one-off bonus
        self.milestones = list(shaping.get("milestones", [0.5, 0.7, 0.9]))
        self.milestone_bonus = float(shaping.get("milestone_bonus", 5.0))
        self.soc_miss_scale = float(shaping.get("soc_miss_scale", 800.0))

        # ---- per-episode mutable state ----
        self._prev_soc      = None
        self._prev_qfade    = None
        self._hit           = set()   # milestones already awarded this episode

    # ----------------------------------------------------------
    def reset_milestones(self, initial_soc: float):
        """Call once per episode reset. Establishes the baselines used for
        per-step deltas (SOC progress, Qfade increment) and clears the
        milestone-awarded set."""
        self._prev_soc   = float(initial_soc)
        self._prev_qfade = 0.0      # Qfade starts at 0 each episode (fresh state)
        self._hit        = set()

    # ----------------------------------------------------------
    def compute(self, soc, tcell, v_pack, p_pack_kw, q_fade,
                tariff_rs_per_kwh, terminated, i_cell, is_final=False):
        """Return (reward, info_dict). Called once per env.step().
        `tcell` is the CORE temperature; `q_fade` is cumulative."""
        if self._prev_soc is None:
            # Defensive: env should have called reset_milestones, but don't
            # crash if it didn't -- initialise lazily.
            self._prev_soc = float(soc)
            self._prev_qfade = float(q_fade)

        # ---------------- 1. SPEED (SOC progress) ----------------
        d_soc = float(soc) - self._prev_soc           # progress this step (>0 charging)
        r_speed = self.speed_scale * d_soc

        # milestone bonuses (one-off as SOC crosses each threshold)
        for m in self.milestones:
            if m not in self._hit and soc >= m:
                r_speed += self.milestone_bonus
                self._hit.add(m)

        # ---------------- 2. THERMAL (core temperature) ----------------
        # 0 below the soft warning; smooth quadratic ramp warning->limit.
        if tcell <= self.tcell_warn:
            r_thermal = 0.0
        else:
            frac = (tcell - self.tcell_warn) / max(self.tcell_max - self.tcell_warn, 1e-6)
            frac = min(max(frac, 0.0), 1.0)
            r_thermal = -self.thermal_scale * (frac ** 2)

        # ---------------- 3. TARIFF (energy cost this step) ----------------
        # cost [Rs] = power [kW] * dt [h] * tariff [Rs/kWh]
        energy_kwh = max(p_pack_kw, 0.0) * self.dt_h
        cost_rs    = energy_kwh * float(tariff_rs_per_kwh)
        r_tariff   = -self.tariff_scale * cost_rs

        # ---------------- 4. DEGRADATION (Qfade increment) ----------------
        d_qfade = max(float(q_fade) - self._prev_qfade, 0.0)
        r_degradation = -self.degradation_scale * d_qfade

        # ---------------- terminal events ----------------
        r_terminal = 0.0
        thermal_runaway = tcell >= self.tcell_max
        if thermal_runaway:
            r_terminal -= self.runaway_penalty
        if terminated and soc >= self.soc_target:
            r_terminal += self.success_bonus
        # Linear SoC-shortfall penalty at episode end (adapted from the SoC
        # deviation penalty of Wu et al. 2021, Eq. 23, using a linear form
        # suited to a REACH-target objective rather than their hold-setpoint
        # quadratic). Fires when the episode ends below target -- by success
        # termination is impossible here, so this only hits truncation/early
        # stop. Removes the "stall just below target" local optimum by making
        # the reward monotonic-increasing in final SoC.
        if (is_final or terminated) and soc < self.soc_target:
            r_terminal -= self.soc_miss_scale * (self.soc_target - soc)

        # ---------------- weighted sum ----------------
        reward = (
            self.w_speed       * r_speed
            + self.w_thermal     * r_thermal
            + self.w_tariff      * r_tariff
            + self.w_degradation * r_degradation
            + r_terminal
        )

        # advance per-step baselines
        self._prev_soc   = float(soc)
        self._prev_qfade = float(q_fade)

        info = {
            "r_total":       float(reward),
            "r_speed":       float(self.w_speed * r_speed),
            "r_thermal":     float(self.w_thermal * r_thermal),
            "r_tariff":      float(self.w_tariff * r_tariff),
            "r_degradation": float(self.w_degradation * r_degradation),
            "r_terminal":    float(r_terminal),
            "cost_rs":       float(cost_rs),
            "d_soc":         float(d_soc),
            "d_qfade":       float(d_qfade),
        }
        return float(reward), info


# ==============================================================
# Self-test (no MATLAB needed) -- exercises the reward over a few
# synthetic steps and checks each term behaves with the right sign.
# ==============================================================
if __name__ == "__main__":
    cfg = {
        "battery": {"soc_target": 0.90, "tcell_max": 323.15, "tcell_warn": 318.15},
        "simulation": {"dt_seconds": 1.0},
        "reward": {"weights": {"speed": 1.0, "thermal": 1.0,
                               "tariff": 1.0, "degradation": 1.0}},
    }
    r = ThermalTariffReward(cfg)
    r.reset_milestones(initial_soc=0.20)

    print("step  reward   r_speed r_thermal r_tariff r_degr  note")
    scenarios = [
        # soc,  Tcore[K], Ppack, qfade,  tariff, term, note
        (0.21, 298.15,  50.0, 1e-5, 5.00, False, "cheap solar, cool"),
        (0.23, 305.15,  70.0, 3e-5, 9.30, False, "expensive, warm"),
        (0.50, 319.15,  70.0, 6e-5, 9.30, False, "milestone+warn temp"),
        (0.90, 322.00,  70.0, 9e-5, 9.30, True,  "success at target"),
        (0.91, 323.50,  70.0, 1.2e-4,9.30, False, "thermal runaway"),
    ]
    for i, (soc, tc, pp, qf, tar, term, note) in enumerate(scenarios, 1):
        rew, info = r.compute(soc=soc, tcell=tc, v_pack=350.0, p_pack_kw=pp,
                              q_fade=qf, tariff_rs_per_kwh=tar,
                              terminated=term, i_cell=50.0)
        print(f"{i:>4}  {rew:7.2f}  {info['r_speed']:7.2f} "
              f"{info['r_thermal']:8.2f} {info['r_tariff']:8.2f} "
              f"{info['r_degradation']:7.3f}  {note}")
    print("\nChecks: r_speed>0 when charging, r_thermal<0 only when warm,")
    print("r_tariff more negative when expensive, success/runaway terminal applied.")