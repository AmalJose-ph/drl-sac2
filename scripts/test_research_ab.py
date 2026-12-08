# Offline test for research_ab.py: fake plant (no MATLAB / SB3). Run:
#   python scripts/test_research_ab.py
import contextlib, os, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import research_eval as re
import research_ab as ab


class TG:
    SOLAR_START_HOUR, SOLAR_END_HOUR = 9.0, 16.0
    hour = 0.0


class FakeEnv:
    """Lumped thermal + coulomb-counting plant with the info fields run_ep uses."""
    def __init__(self, cfg):
        s, b = cfg["simulation"], cfg["battery"]
        self.episode_steps, self.dt_seconds = s["episode_steps"], float(s["dt_seconds"])
        self.soc_target, self.tcell_max, self.soc_init = b["soc_target"], b["tcell_max"], 0.5
        self._ambient_tier = 43

    def _get_tambient_profile(self):
        return np.full(self.episode_steps, self._ambient_tier + 273.15, np.float32)

    def reset(self):
        self.k, self.h0 = 0, TG.hour
        self.Ta = float(self._get_tambient_profile()[0])
        self._x = np.array([self.soc_init, 0, 0, self.Ta, self.Ta, 0.0])
        self._last_obs_raw = np.array([0, 0, 0, 350.0] + [0] * 7, np.float32)
        return np.zeros(11, np.float32), {"step": 0, "soc": self.soc_init,
                                         "solar_hour": 9 <= self.h0 % 24 < 16}

    def step(self, a):
        i = float(np.clip(a[0], 0, 200)); prev = self._x.copy(); self.k += 1
        for _ in range(int(self.dt_seconds)):
            self._x[0] += i / (80.8 * 3600)
            self._x[3] += (i * i * 0.012 - 60.0 * (self._x[3] - self.Ta)) / 4000.0
            if self._x[0] >= self.soc_target or self._x[3] >= self.tcell_max:
                break
        c = (self.h0 + self.k * self.dt_seconds / 3600) % 24
        run = self._x[3] >= self.tcell_max
        term = bool(self._x[0] >= self.soc_target or run)
        info = dict(step=self.k, soc=float(self._x[0]), t_core=float(self._x[3]),
                    thermal_runaway=run, x_prev=prev, v_pack=350.0,
                    p_pack_kw=(350 * i + i * i * 0.05) / 1000,
                    tariff_rs_per_kwh=5.0 if 9 <= c < 16 else 9.282,
                    solar_hour=9 <= c < 16)
        return np.zeros(11, np.float32), 0.0, term, (self.k >= self.episode_steps and not term), info

    def close(self):
        pass


@contextlib.contextmanager
def forced(h):
    TG.hour = float(h); yield


def rule(i_max, soc_t, tw, tl):
    def pol(o, info):
        T = info.get("t_core", 0.0)
        return np.array([i_max * max(min((tl - T) / (tl - tw), 1.0), 0.1) if T >= tw else i_max],
                        np.float32)
    return pol


ev = types.SimpleNamespace(TariffGenerator=TG, forced_start_hour=forced,
                           make_const_policy=lambda amp: (lambda o, i: np.array([amp], np.float32)),
                           make_rule_based_policy=rule)


def make_env(ev_, dt, steps, tier=None, soc_init=0.5):
    cfg = {"pack": {"I_pack_max": 200.0, "Q_pack_Ah": 80.0},
           "battery": {"tcell_max": 323.15, "soc_target": 0.9, "tcell_warn": 318.15},
           "simulation": {"dt_seconds": dt, "episode_steps": steps}}
    return FakeEnv(cfg), cfg


class M:  # fake SAC: 150 A in solar-ish obs, constant here
    def predict(self, o, deterministic=True):
        return np.array([150.0], np.float32), None


re._ev = lambda: ev
re.make_env = make_env
ab._load = lambda p: M()
re.RES = tempfile.mkdtemp()

# 1. shield(d_min=0) == research_eval.throttle(band=...) incl. deferral
_, cfg = make_env(ev, 60.0, 240)
base = lambda o, i: np.array([150.0], np.float32)
rng = np.random.default_rng(0)
A = ab.shield(base, cfg, 3.0, 1.0, defer=(9, 16, 1.3))
B = re.throttle(base, cfg, band=(3.0, 1.0), defer=(9, 16, 1.3))
for k in range(2000):
    info = dict(step=int(rng.integers(0, 240)) if k else 0, soc=float(rng.uniform(.1, .9)),
                t_core=float(rng.uniform(316, 324)), clock_h=float(rng.uniform(0, 24)),
                solar_hour=bool(rng.integers(2)))
    assert abs(A(None, info)[0] - B(None, info)[0]) < 1e-6
# 2. band factor edges
assert ab.band_factor(320.0, 323.15, 3, 1) == 1.0 and ab.band_factor(322.15, 323.15, 3, 1) == 0.0
assert ab.band_factor(322.2, 323.15, 3, 1, 0.1) == 0.1 and ab.band_factor(322.7, 323.15, 3, 1, 0.1) == 0.0
print("unit checks OK")

# 3. end-to-end drivers on the fake plant
sys.argv = ["x", "band", "--model", "fake", "--lo", "3,5", "--hi", "1", "--hours", "4,12"]
ab.main()
sys.argv = ["x", "base", "--model", "fake", "--lo", "3", "--hi", "1", "--windows", "4",
            "--tiers", "43", "--socs", "0.5", "--hours", "4,7,12"]
ab.main()
print("driver checks OK")