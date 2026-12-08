# =============================================================
# tariff_generator.py -- KSERC Time-of-Day tariff profile generator
# Fresh, self-contained rebuild.
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================
#
# REGULATORY BASIS
# ----------------
# Kerala State Electricity Regulatory Commission (KSERC) Time-of-Day (ToD)
# tariff for EV charging stations (Tariff Order dated 5 Dec 2024, clarified
# May 2025), applicable to both LT and HT connections:
#
#   - Solar hours   : 09:00-16:00, tariff = 0.70 x ART
#   - Non-solar hours: remaining hours,  tariff = 1.30 x ART
#   - EV charging stations are exempt from fixed/demand charges (not
#     modelled here since the environment only prices energy, Rs/kWh).
#
# where ART = Average Ruling Tariff (a regulator-set reference rate that is
# periodically revised). THE 0.70/1.30 MULTIPLIER STRUCTURE IS THE DURABLE
# REGULATORY RULE; THE ART VALUE ITSELF IS A SNAPSHOT AND SHOULD BE UPDATED
# TO THE CURRENT KSERC-PUBLISHED FIGURE BEFORE FINAL SUBMISSION.
#
# Default ART used here: Rs 7.14/kWh, which reproduces the commonly-cited
# solar/non-solar figures of ~Rs 5.00/kWh and ~Rs 9.30/kWh
# (0.70*7.14=5.00, 1.30*7.14=9.28~9.30). Verify against the latest KSERC
# tariff order before citing in the manuscript.

import numpy as np


class TariffGenerator:
    SOLAR_START_HOUR = 9.0
    SOLAR_END_HOUR   = 16.0
    SOLAR_MULTIPLIER     = 0.70
    NON_SOLAR_MULTIPLIER = 1.30

    def __init__(self, episode_steps: int, art_rs_per_kwh: float = 7.14,
                 dt_seconds: float = 1.0):
        """
        episode_steps   : number of control steps per episode
        art_rs_per_kwh  : Average Ruling Tariff [Rs/kWh] -- UPDATE to the
                          current KSERC-published value before final use.
        dt_seconds      : control timestep [s] (must match evcs_params.Ts)
        """
        self.episode_steps = episode_steps
        self.art = art_rs_per_kwh
        self.dt = dt_seconds
        self.solar_rate     = self.SOLAR_MULTIPLIER * self.art
        self.non_solar_rate = self.NON_SOLAR_MULTIPLIER * self.art

    # ----------------------------------------------------------
    @staticmethod
    def is_solar_hour(hour_of_day: float) -> bool:
        """hour_of_day: float hours, wraps at 24 (e.g. 25.5 -> 1.5)."""
        h = hour_of_day % 24.0
        return TariffGenerator.SOLAR_START_HOUR <= h < TariffGenerator.SOLAR_END_HOUR

    @staticmethod
    def random_start_hour(rng: np.random.Generator = None) -> float:
        """Uniform random episode-start hour in [0, 24) for training
        diversity across solar/non-solar regimes."""
        if rng is None:
            rng = np.random.default_rng()
        return float(rng.uniform(0.0, 24.0))

    # ----------------------------------------------------------
    def generate(self, start_hour: float, mode: str = 'kserc') -> np.ndarray:
        """
        Generate a per-step tariff profile [Rs/kWh] for one episode.

        start_hour : hour-of-day (0-24) at which the episode begins
        mode       : 'kserc' (the only mode implemented; kept as a
                     parameter for forward compatibility with alternative
                     tariff schedules, e.g. flat-rate ablations)
        """
        if mode != 'kserc':
            raise ValueError(f"Unknown tariff mode '{mode}'. Only 'kserc' is implemented.")

        t = np.arange(self.episode_steps, dtype=np.float64)
        hours = (start_hour + t * self.dt / 3600.0) % 24.0
        solar_mask = (hours >= self.SOLAR_START_HOUR) & (hours < self.SOLAR_END_HOUR)
        profile = np.where(solar_mask, self.solar_rate, self.non_solar_rate)
        return profile.astype(np.float32)

    def generate_normalised(self, start_hour: float, mode: str = 'kserc') -> np.ndarray:
        """Same as generate(), but normalised to [0,1] for use as a direct
        observation-space component (matching the env's P_tariff field)."""
        profile = self.generate(start_hour, mode)
        lo, hi = self.solar_rate, self.non_solar_rate
        return ((profile - lo) / (hi - lo + 1e-8)).astype(np.float32)


# ==============================================================
# Self-test
# ==============================================================
if __name__ == '__main__':
    tg = TariffGenerator(episode_steps=3600)

    print(f"Solar rate: Rs {tg.solar_rate:.2f}/kWh, Non-solar rate: Rs {tg.non_solar_rate:.2f}/kWh")

    # Episode starting at 08:00 should show a transition into solar hours at 09:00
    profile = tg.generate(start_hour=8.0)
    print(f"\nEpisode starting 08:00 (3600s = 1hr):")
    print(f"  t=0 (08:00, non-solar): Rs {profile[0]:.2f}/kWh")
    print(f"  t=3599 (08:59:59, still non-solar): Rs {profile[3599]:.2f}/kWh")
    changed = np.where(profile != profile[0])[0]
    if changed.size:
        print(f"  Transition to solar rate at step {changed[0]} (expected 3600s, "
              f"the very end of this 1hr episode)")
    else:
        print(f"  No transition within episode (stayed non-solar throughout, "
              f"as expected for a 1hr episode starting 08:00, since solar "
              f"begins exactly at the 3600s mark)")

    # Episode starting at 10:00 should be entirely solar-rate for an hour
    profile2 = tg.generate(start_hour=10.0)
    print(f"\nEpisode starting 10:00: all solar? {np.all(profile2 == tg.solar_rate)}")

    # Episode starting at 15:30 should transition OUT of solar mid-episode
    profile3 = tg.generate(start_hour=15.5)
    changed3 = np.where(profile3 != profile3[0])[0]
    print(f"\nEpisode starting 15:30: transitions to non-solar at step "
          f"{changed3[0] if changed3.size else 'N/A'} (expected 1800, i.e. 30min, "
          f"since solar ends at 16:00)")

    print(f"\nis_solar_hour(12.0) = {TariffGenerator.is_solar_hour(12.0)} (expect True, noon)")
    print(f"is_solar_hour(20.0) = {TariffGenerator.is_solar_hour(20.0)} (expect False, 8pm)")
    print(f"is_solar_hour(25.0) = {TariffGenerator.is_solar_hour(25.0)} "
          f"(expect False: 25.0 wraps to 1.0 = 1am, not a solar hour)")
    print(f"is_solar_hour(33.0) = {TariffGenerator.is_solar_hour(33.0)} "
          f"(expect True: 33.0 wraps to 9.0 = 9am, start of solar window)")