# =============================================================
# callbacks.py -- TensorBoard diagnostics for EVCS-DRL SAC training.
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================
#
# EpisodeDiagnostics logs, per rollout:
#   reward/r_speed, r_thermal, r_tariff, r_degradation   (mean per-step term)
#   episode/final_soc_mean      (mean final SOC of episodes that ended)
#   episode/success_rate        (fraction reaching soc_target)
#   episode/runaway_rate        (fraction ending in thermal runaway)
#   episode/cost_rs_mean        (mean cumulative energy cost per episode)
#
# Without this, SB3 only surfaces ep_rew_mean -- which tells you the total
# but not WHY (which term dominates) or WHETHER episodes succeed. These
# scalars are what make a training run diagnosable.

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EpisodeDiagnostics(BaseCallback):
    def __init__(self, soc_target: float = 0.90, verbose: int = 0):
        super().__init__(verbose)
        self.soc_target = soc_target
        self._term_keys = ["r_speed", "r_thermal", "r_tariff", "r_degradation"]
        # accumulate per-episode cost across steps (info has per-step cost_rs)
        self._cost_accum = None   # one running total per parallel env

    def _on_training_start(self) -> None:
        n_envs = getattr(self.training_env, "num_envs", 1)
        self._cost_accum = np.zeros(n_envs, dtype=np.float64)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", None)
        if dones is None:
            dones = [False] * len(infos)

        # --- per-step reward-term means ---
        for key in self._term_keys:
            vals = [i[key] for i in infos if key in i]
            if vals:
                self.logger.record_mean(f"reward/{key}", float(np.mean(vals)))

        # --- accumulate per-env energy cost; flush on episode end ---
        finals, successes, runaways, costs = [], [], [], []
        for idx, info in enumerate(infos):
            if "cost_rs" in info and self._cost_accum is not None:
                self._cost_accum[idx] += float(info["cost_rs"])
            if dones[idx]:
                finals.append(float(info.get("soc", np.nan)))
                successes.append(1.0 if info.get("soc", 0.0) >= self.soc_target else 0.0)
                runaways.append(1.0 if info.get("thermal_runaway") else 0.0)
                if self._cost_accum is not None:
                    costs.append(float(self._cost_accum[idx]))
                    self._cost_accum[idx] = 0.0

        if finals:
            self.logger.record_mean("episode/final_soc_mean", float(np.mean(finals)))
            self.logger.record_mean("episode/success_rate",  float(np.mean(successes)))
            self.logger.record_mean("episode/runaway_rate",  float(np.mean(runaways)))
            if costs:
                self.logger.record_mean("episode/cost_rs_mean", float(np.mean(costs)))
        return True