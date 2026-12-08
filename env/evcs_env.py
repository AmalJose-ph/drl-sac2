# =============================================================
# evcs_env.py  -- CORRECTED, pack-level, Markov-correct environment
# Replaces the previous design entirely (O(n^2) MATLAB re-simulation,
# warm-start-pinned SOC, broken (s,a,s') causality).
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================
#
# ARCHITECTURE
# ------------
# - Action space:      pack-level charging current, I_pack in [0, 200] A
#                       (matches the 106S2P / ~50kW-class DC fast-charging
#                       pack scaling in evcs_params.m / pack_step_fn.m)
# - Physics call:      ONE call to pack_step_fn per env.step(), via the
#                       MATLAB Engine ("function" backend -- no Simulink in
#                       the training loop). pack_step_fn is a PURE function
#                       of (x_prev, I_pack, T_ambient); the env owns x_prev
#                       between steps. This guarantees the Markov property:
#                       next_state depends only on (state, action), never on
#                       future actions or re-simulated history.
# - Observation space: 11-D, ALL PACK-LEVEL where applicable:
#                       [SOC, T_core, T_surface, V_pack, I_pack, R_internal,
#                        Q_gen, Q_fade, SOH, T_ambient, P_tariff]
#                       UPGRADE (2026): the single lumped T_cell is replaced
#                       by a DUAL-NODE thermal pair (T_core, T_surface), and a
#                       semi-empirical SOH proxy (1 - Qfade/Qfade_EOL) is added,
#                       making the environment health-aware. SOC, T_core,
#                       T_surface, R_internal, Q_gen, Q_fade, SOH remain
#                       cell-level physics quantities (one representative cell;
#                       SOC is identical at pack/cell level under the
#                       current-balanced assumption in evcs_params.m).
#                       V_pack and I_pack are pack-level so the agent reasons
#                       in the same units as its own action and the EVCS/tariff
#                       cost. Thermal safety keys on T_core (the internal
#                       hot-spot), which can exceed T_surface under load.

import gymnasium as gym
import numpy as np
import yaml
import os
import sys
from gymnasium import spaces

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from reward import ThermalTariffReward
from tariff_generator import TariffGenerator
from nasa_loader import NASABatteryLoader


class EVChargingEnv(gym.Env):
    """
    EV Charging Environment -- pack-level action/observation, Markov-correct.

    One physics call per step (pack_step_fn), O(1) per step / O(n) per
    episode. No re-simulation of history, no padding, no warm-start pinning.
    """

    metadata = {"render_modes": []}

    def __init__(self, config_path: str = None, config: dict = None,
                 matlab_engine=None):
        super().__init__()

        if config is not None:
            self.config = config
        elif config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f)
        else:
            raise ValueError("Provide config_path or config dict.")

        bat        = self.config["battery"]
        sim_cfg    = self.config["simulation"]
        pack_cfg   = self.config["pack"]

        # ---- pack-level constants (mirrors evcs_params.m P.pack) --------
        self.Ns           = pack_cfg["Ns"]
        self.Np           = pack_cfg["Np"]
        self.I_pack_max   = pack_cfg["I_pack_max"]      # 200 A
        self.I_pack_min   = 0.0
        self.P_pack_max_kW = pack_cfg["P_pack_max_kW"]  # ~70 kW

        # ---- action space: PACK-level current ----------------------------
        self.action_space = spaces.Box(
            low=np.float32(self.I_pack_min),
            high=np.float32(self.I_pack_max),
            shape=(1,), dtype=np.float32
        )

        # ---- observation bounds: 11-D, pack-level V/I, dual-node + SOH ----
        V_pack_max = self.Ns * bat["vcell_max"]
        V_pack_min = self.Ns * bat["vcell_min"]
        self.obs_low = np.array([
            bat["soc_min"], bat["tcell_min"], bat["tcell_min"], V_pack_min,
            self.I_pack_min, bat["rinternal_min"],
            bat["qgen_min"], bat["qfade_min"], bat["soh_min"],
            bat["tambient_min"], bat["ptariff_min"],
        ], dtype=np.float32)
        self.obs_high = np.array([
            bat["soc_max"], bat["tcell_max"], bat["tcell_max"], V_pack_max,
            self.I_pack_max, bat["rinternal_max"],
            bat["qgen_max"], bat["qfade_max"], bat["soh_max"],
            bat["tambient_max"], bat["ptariff_max"],
        ], dtype=np.float32)

        self.observation_space = spaces.Box(
            low=np.zeros(11, dtype=np.float32),
            high=np.ones(11, dtype=np.float32),
            shape=(11,), dtype=np.float32
        )

        # ---- episode parameters ----------------------------------------
        self.episode_steps = sim_cfg["episode_steps"]
        self.soc_target    = bat["soc_target"]
        self.tcell_max      = bat["tcell_max"]      # thermal limit, applied to T_core
        self.soc_init       = bat["soc_init"]
        self.tcore_init     = bat.get("tcore_init", bat["tcell_init"])
        self.tsurface_init  = bat.get("tsurface_init", bat["tcell_init"])

        # ---- control dt vs physics dt (long-horizon support) -----------
        # dt_seconds is the WALL-CLOCK duration of one control step / one
        # env.step() / one reward.compute() call -- reward.py and
        # tariff_generator.py both already read sim.dt_seconds with exactly
        # that meaning, so it keeps that meaning here too (no reward.py
        # changes needed). physics_dt_seconds is the frozen MATLAB forward-
        # Euler integration step (matches P.Ts in evcs_params.m, always
        # 1.0s) -- it is NOT a tunable physics parameter, just documents the
        # step size the validated .m core actually integrates at.
        # When dt_seconds > physics_dt_seconds (e.g. a 60s control step over
        # an 8h plug-in horizon), step() holds the action for n_substeps
        # consecutive 1s physics calls so control rate decouples from the
        # frozen integration step without touching the .m files. Default
        # (both 1.0) reproduces today's 1 Hz fast-charge mode exactly.
        self.dt_seconds         = float(sim_cfg.get("dt_seconds", 1.0))
        self.physics_dt_seconds = float(sim_cfg.get("physics_dt_seconds", 1.0))
        self._n_substeps        = max(1, int(round(self.dt_seconds / self.physics_dt_seconds)))
        # Ambient tier (None/null = random across all loaded NASA tiers;
        # 4/24/43 = force that degC tier). Set in config.simulation.ambient_tier.
        self._ambient_tier  = sim_cfg.get("ambient_tier", None)

        # ---- episode state ----------------------------------------------
        self._step_count      = 0
        self._x               = None     # 6-element cell state, owned here
        self._tariff_profile  = None
        self._tambient_profile = None
        self._start_hour       = 0.0
        self._episode_num      = 0
        self._episode_reward   = 0.0
        self._last_obs_raw     = None    # diagnostic-only: pre-normalisation obs (see _assemble_obs)

        # ---- MATLAB engine (function backend: battery_step_fn / pack_step_fn) ----
        if matlab_engine is not None:
            self.eng = matlab_engine
            self._owns_engine = False
        else:
            import matlab.engine
            self.eng = matlab.engine.start_matlab()
            self.eng.addpath(self.config["matlab"]["model_path"], nargout=0)
            self._owns_engine = True

        self.reward_fn  = ThermalTariffReward(self.config)
        # BUG FIX: this previously omitted dt_seconds, so TariffGenerator
        # always defaulted to assuming 1 control step = 1 real second
        # regardless of sim.dt_seconds -- harmless while dt_seconds was
        # always 1.0, but would silently desync time-of-day from wall-clock
        # time in long-horizon (dt_seconds > 1) mode.
        self.tariff_gen = TariffGenerator(self.episode_steps, dt_seconds=self.dt_seconds)

        # NASA data dir: from config['paths']['nasa_data_dir'] if present,
        # resolved relative to the PROJECT ROOT (parent of this file's dir).
        # Falls back to the legacy ../data/nasa/extracted layout.
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..")
        )
        nasa_cfg = self.config.get("paths", {}).get("nasa_data_dir", None)
        if nasa_cfg:
            nasa_path = nasa_cfg if os.path.isabs(nasa_cfg) \
                else os.path.join(project_root, nasa_cfg)
        else:
            nasa_path = os.path.join(project_root, "data", "nasa", "extracted")
        self.nasa = NASABatteryLoader(nasa_path)
        try:
            self.nasa.load_all()
            self._nasa_available = True
        except Exception as e:
            self._nasa_available = False
            print(f"[EVChargingEnv] NASA not available: {e}. Using constant T_ambient.")

    # ----------------------------------------------------------
    # GYMNASIUM API
    # ----------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._episode_num   += 1
        self._step_count      = 0
        self._episode_reward  = 0.0

        self._start_hour      = TariffGenerator.random_start_hour()
        self._tariff_profile  = self.tariff_gen.generate(
            start_hour=self._start_hour, mode='kserc'
        )
        self._tambient_profile = self._get_tambient_profile()

        # Initial cell state. When an ambient tier is forced, the cell starts
        # EQUILIBRATED to that ambient (a cell sitting in a 43C environment is
        # at ~43C, not 25C) so the thermal stress is correct from t=0. When
        # ambient is random/mild, use the configured init temps.
        if self._ambient_tier is not None:
            t0 = float(self._tambient_profile[0])
            tcore0, tsurf0 = t0, t0
        else:
            tcore0, tsurf0 = self.tcore_init, self.tsurface_init

        # 6-element dual-node state: [SOC, V1, V2, T_core, T_surface, Q_fade]
        self._x = np.array([
            self.soc_init, 0.0, 0.0, tcore0, tsurf0, 0.0
        ], dtype=np.float64)

        # Build the t=0 observation from the REAL physics at I_pack=0
        # (a true zero-action probe), not an approximation -- this keeps
        # every observation in the episode, including the first, exact.
        t_amb0 = float(self._tambient_profile[0])
        _, obs_cell0, pack_obs0 = self.eng.pack_step_fn(
            self._to_matlab_col(self._x), 0.0, t_amb0, nargout=3
        )
        obs_cell0 = np.array(obs_cell0, dtype=np.float64).reshape(-1)
        pack_obs0 = np.array(pack_obs0, dtype=np.float64).reshape(-1)

        # Milestone reset uses the actual initial SOC (now that obs_cell0
        # exists -- this previously referenced obs_cell0 before it was
        # defined, which would crash on the first reset).
        self.reward_fn.reset_milestones(initial_soc=float(obs_cell0[0]))

        tariff0 = float(self._tariff_profile[0])
        obs = self._assemble_obs(obs_cell0, pack_obs0, t_amb0, tariff0)
        info = {
            "step": 0,
            "episode_num": self._episode_num,
            "start_hour": self._start_hour,
            "solar_hour": self.tariff_gen.is_solar_hour(self._start_hour),
            "soc": float(self._x[0]),
        }
        return obs, info

    def step(self, action: np.ndarray):
        i_pack = float(np.clip(action[0], self.I_pack_min, self.I_pack_max))
        self._step_count += 1
        step_idx = self._step_count - 1
        is_final = (self._step_count >= self.episode_steps)

        t_amb = float(self._tambient_profile[step_idx])

        # ----------------------------------------------------------
        # THE FIX (original): exactly one physics call per CONTROL step in
        # fast-charge mode (_n_substeps==1). pack_step_fn is a pure function
        # of (x_prev, I_pack, T_ambient) -- next state depends only on this
        # step's actual state and action. No re-simulation, no padding, no
        # leakage from future actions.
        #
        # LONG-HORIZON EXTENSION: when dt_seconds > physics_dt_seconds, the
        # action is held constant (zero-order hold) for _n_substeps
        # consecutive 1s physics calls, so the validated .m core still only
        # ever integrates at its own frozen Ts -- the control rate is purely
        # a Python-side decoupling. Breaks early if the episode would
        # terminate mid-block (target reached or thermal runaway), so we
        # never keep integrating physics-seconds past a termination event.
        # ----------------------------------------------------------
        state_prev = self._x.copy()
        for _ in range(self._n_substeps):
            x_next, obs_cell, pack_obs = self.eng.pack_step_fn(
                self._to_matlab_col(self._x), i_pack, t_amb, nargout=3
            )
            x_next   = np.array(x_next, dtype=np.float64).reshape(-1)
            obs_cell = np.array(obs_cell, dtype=np.float64).reshape(-1)
            pack_obs = np.array(pack_obs, dtype=np.float64).reshape(-1)
            self._x = x_next
            if obs_cell[0] >= self.soc_target or obs_cell[1] >= self.tcell_max:
                break

        soc_now    = float(obs_cell[0])
        tcore_now  = float(obs_cell[1])
        tsurf_now  = float(obs_cell[2])
        v_pack     = float(pack_obs[0])
        p_pack_kw  = float(pack_obs[1])
        i_pack_actual = float(pack_obs[2])
        soh_now    = float(obs_cell[8])

        # Thermal safety keys on the CORE (internal hot-spot), which runs
        # hotter than the surface under load -- this is the whole point of
        # the dual-node upgrade.
        thermal_runaway = tcore_now >= self.tcell_max
        terminated = bool(soc_now >= self.soc_target or thermal_runaway)
        truncated  = bool(is_final and not terminated)

        tariff_t = float(self._tariff_profile[step_idx])

        reward, rwd_info = self.reward_fn.compute(
            soc=soc_now, tcell=tcore_now, v_pack=v_pack,
            p_pack_kw=p_pack_kw, q_fade=float(obs_cell[7]),
            tariff_rs_per_kwh=tariff_t, terminated=terminated,
            i_cell=float(obs_cell[4]), is_final=is_final,
        )
        self._episode_reward += reward

        obs = self._assemble_obs(obs_cell, pack_obs, t_amb, tariff_t)

        info = {
            **rwd_info,
            "step": self._step_count,
            "episode_num": self._episode_num,
            "episode_reward": round(self._episode_reward, 4),
            "thermal_runaway": thermal_runaway,
            "soc": soc_now, 
            "t_core": tcore_now, "t_surface": tsurf_now, "soh": soh_now,
            "v_pack": v_pack, "p_pack_kw": p_pack_kw,
            "tariff_rs_per_kwh": tariff_t,
            "i_pack_actual": i_pack_actual,
            # ---- read-only diagnostic fields for evaluate.py --trace -------
            # These surface values step() already computes internally (the
            # state/observation vectors flowing through the pure pack_step_fn
            # call above); exposing them changes no physics/reward/training
            # behaviour, only what is visible in info for logging.
            "x_prev": state_prev,
            "x_next": self._x.copy(),
            "obs_cell_raw": obs_cell.copy(),
            "pack_obs_raw": pack_obs.copy(),
            "rl_obs_raw": self._last_obs_raw.copy(),
            "t_ambient": t_amb,
            "solar_hour": self.tariff_gen.is_solar_hour(
                self._start_hour + self._step_count * self.dt_seconds / 3600
            ),
        }
        return obs, reward, terminated, truncated, info

    def close(self):
        if self._owns_engine and self.eng is not None:
            self.eng.quit()
            self.eng = None

    # ----------------------------------------------------------
    # HELPERS
    # ----------------------------------------------------------

    def _assemble_obs(self, obs_cell, pack_obs, t_amb, tariff):
        # obs_cell (9-D): [SOC, T_core, T_surface, V_terminal, I_cell,
        #                  R_internal, Q_gen, Q_fade, SOH]
        soc        = obs_cell[0]
        t_core     = obs_cell[1]
        t_surface  = obs_cell[2]
        r_internal = obs_cell[5]
        q_gen      = obs_cell[6]
        q_fade     = obs_cell[7]
        soh        = obs_cell[8]
        v_pack, _, i_pack_actual, _ = pack_obs
        # 11-D: [SOC, T_core, T_surface, V_pack, I_pack, R_internal,
        #        Q_gen, Q_fade, SOH, T_ambient, P_tariff]
        full = np.array([
            soc, t_core, t_surface, v_pack, i_pack_actual, r_internal,
            q_gen, q_fade, soh, t_amb, tariff
        ], dtype=np.float32)
        # Diagnostic-only stash: the RL policy only ever sees the normalised
        # return value below; this raw (physical-unit) copy exists purely so
        # evaluate.py --trace can log it (e.g. K, not [0,1]) without changing
        # what the agent observes.
        self._last_obs_raw = full
        return self._normalise(full)

    def _normalise(self, state: np.ndarray) -> np.ndarray:
        clipped = np.clip(state, self.obs_low, self.obs_high)
        normed  = (clipped - self.obs_low) / (self.obs_high - self.obs_low + 1e-8)
        return normed.astype(np.float32)

    def _get_tambient_profile(self) -> np.ndarray:
        # Tier control: config['simulation']['ambient_tier'] may be 4, 24, 43
        # (a specific NASA ambient tier in degC) or null/absent (random across
        # all loaded tiers). Forcing a tier is how you create thermal stress
        # (43 degC) where intelligent control matters, vs mild (24 degC) where
        # constant-current is near-optimal.
        if self._nasa_available:
            if self._ambient_tier is not None:
                ids = self.nasa.get_tier_battery_ids(int(self._ambient_tier))
                if ids:
                    bid = ids[np.random.randint(len(ids))]
                    return self.nasa.get_tambient_profile(bid, self.episode_steps)
                # tier requested but no batteries of that tier loaded -> fall back
                # to a synthetic constant profile at the requested tier temp.
                t_k = float(self._ambient_tier) + 273.15
                return np.full(self.episode_steps, t_k, dtype=np.float32)
            battery_ids = list(self.nasa._loaded)
            if battery_ids:
                bid = battery_ids[np.random.randint(len(battery_ids))]
                return self.nasa.get_tambient_profile(bid, self.episode_steps)
        # No NASA data: honour a requested tier as a synthetic constant, else 25C.
        if self._ambient_tier is not None:
            return np.full(self.episode_steps,
                           float(self._ambient_tier) + 273.15, dtype=np.float32)
        return np.full(self.episode_steps, 298.15, dtype=np.float32)

    @staticmethod
    def _to_matlab_col(x):
        import matlab
        return matlab.double(np.asarray(x, dtype=float).reshape(-1, 1).tolist())


if __name__ == '__main__':
    config_path = os.path.join('..', 'config', 'env_config.yaml')
    with open(config_path, encoding='utf-8') as f:
        config = yaml.safe_load(f)

    print('Initialising EVChargingEnv (pack-level, corrected)...')
    env = EVChargingEnv(config=config)

    print('\n--- reset test ---')
    obs, info = env.reset()
    print('Obs shape:', obs.shape, 'Initial SoC:', info['soc'])

    print('\n--- connectivity check: two contrasting pack-level actions ---')
    for trial, i_pack in enumerate([20.0, 200.0], 1):
        obs, info = env.reset()
        soc_start = info['soc']
        done = False
        while not done:
            act = np.array([i_pack], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(act)
            done = terminated or truncated
        print(f"  Trial {trial} | constant I_pack={i_pack:.0f}A | "
              f"steps={info['step']} | SoC {soc_start:.3f} -> {info['soc']:.3f} | "
              f"episode_reward={info['episode_reward']:.2f}")

    env.close()
    print('\nDone. Different final SoC across trials confirms the action is connected '
          'and the physics call is genuinely per-step (no re-simulation).')