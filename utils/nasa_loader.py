# =============================================================
# nasa_loader.py -- NASA PCoE Li-ion Battery Aging Dataset loader
# Fresh, self-contained rebuild.
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================
#
# DATASET STRUCTURE (confirmed against the NASA Ames PCoE Battery Data Set
# README and multiple independent extraction notebooks):
#
#   Each <battery_id>.mat file contains a struct named <battery_id> with a
#   top-level 'cycle' array. Each cycle entry has:
#     - type:               'charge' | 'discharge' | 'impedance'
#     - ambient_temperature: ambient temperature [degC] for that cycle
#     - time:                MATLAB date vector (start time of the cycle)
#     - data:                nested struct of measurements (Voltage_measured,
#                             Current_measured, Temperature_measured, Time, ...)
#
# AMBIENT TEMPERATURE TIERS (confirmed real, not assumed):
#   The 34-cell NASA Battery Data Set spans three ambient tiers: 4 degC,
#   24 degC, and 43 degC. Within this set:
#     - B0005, B0006, B0007, B0018  -> 24 degC ("room temperature") tier
#     - B0029, B0031, B0032 (+ B0030 held out) -> 43 degC tier
#     - B0049, B0050, B0051 (+ B0053-56 in related groups) -> 4 degC tier
#   NOTE: exact battery-ID-to-tier membership should be verified against
#   the README.txt shipped with whichever NASA archive subset you actually
#   download -- battery ID groupings have varied slightly across the
#   dataset's re-releases on different mirrors (NASA Open Data Portal,
#   IEEE DataPort, Kaggle). The TIER value (4/24/43 degC) is the citable,
#   stable fact; the specific ID list below should be cross-checked against
#   your local copy's README before being relied upon for a manuscript.
#
# This loader extracts ambient_temperature as a per-cycle scalar and
# exposes it as a constant-ambient profile for one episode (the dataset
# does not contain a continuously varying ambient signal -- ambient is
# held fixed per battery/test, which is exactly why the THREE TIERS, not
# a single battery, are what provide ambient diversity for training).

import os
import numpy as np

try:
    from scipy.io import loadmat
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# Tier membership -- VERIFY against your local README.txt before final use.
BATTERY_TIER_C = {
    'B0005': 24, 'B0006': 24, 'B0007': 24, 'B0018': 24,
    'B0029': 43, 'B0031': 43, 'B0032': 43,
    'B0049': 4,  'B0050': 4,  'B0051': 4,
}


class NASABatteryLoader:
    def __init__(self, data_dir: str):
        """data_dir: folder containing the downloaded <battery_id>.mat files."""
        self.data_dir = data_dir
        self._loaded = {}   # battery_id -> mean ambient_temperature [degC]

    def load_all(self):
        if not _HAS_SCIPY:
            raise ImportError("scipy is required to read NASA .mat files "
                               "(pip install scipy --break-system-packages)")
        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(f"NASA data directory not found: {self.data_dir}")

        found_any = False
        for battery_id in BATTERY_TIER_C:
            path = os.path.join(self.data_dir, f"{battery_id}.mat")
            if not os.path.isfile(path):
                continue
            ambient_c = self._extract_ambient_temperature(path, battery_id)
            self._loaded[battery_id] = ambient_c
            found_any = True

        if not found_any:
            raise FileNotFoundError(
                f"No recognised NASA .mat files found in {self.data_dir}. "
                f"Expected files named e.g. B0005.mat, B0029.mat, B0049.mat."
            )
        return self._loaded

    def _extract_ambient_temperature(self, path: str, battery_id: str) -> float:
        """Read the per-cycle ambient_temperature field and return its mean
        (NASA's ambient is held ~constant per battery, so mean ~= the set
        tier value; we read the real field rather than trusting the lookup
        table alone, as a cross-check)."""
        mat = loadmat(path)
        cycles = mat[battery_id][0, 0]['cycle'][0]
        temps = []
        for c in cycles:
            try:
                t = float(np.asarray(c['ambient_temperature']).reshape(-1)[0])
                temps.append(t)
            except (KeyError, IndexError, ValueError):
                continue
        if not temps:
            # Fall back to the documented tier value if the field is missing
            # or unparseable for this archive mirror.
            return float(BATTERY_TIER_C.get(battery_id, 24))
        return float(np.mean(temps))

    def get_tambient_profile(self, battery_id: str, n_steps: int) -> np.ndarray:
        """Return a constant-ambient profile [K] of length n_steps for the
        given battery's tier. NASA ambient is per-test constant, not a time
        series, so this is the correct representation -- ambient DIVERSITY
        comes from sampling across battery_ids/tiers between episodes, not
        from within-episode variation."""
        if battery_id not in self._loaded:
            raise KeyError(f"{battery_id} not loaded. Call load_all() first.")
        ambient_c = self._loaded[battery_id]
        ambient_k = ambient_c + 273.15
        return np.full(n_steps, ambient_k, dtype=np.float32)

    def get_tier_battery_ids(self, tier_c: int) -> list:
        """Return battery IDs belonging to a given ambient tier (4, 24, or 43)."""
        return [bid for bid, t in BATTERY_TIER_C.items()
                if t == tier_c and bid in self._loaded]

    def sample_battery_id(self, rng: np.random.Generator = None) -> str:
        """Uniformly sample a loaded battery id (for training-episode
        ambient diversity across tiers)."""
        if not self._loaded:
            raise RuntimeError("No batteries loaded. Call load_all() first.")
        ids = list(self._loaded.keys())
        if rng is None:
            rng = np.random.default_rng()
        return ids[rng.integers(len(ids))]


# ==============================================================
# Self-test (synthetic .mat-shaped data, since real NASA files are large
# binary downloads not available in this environment -- this validates the
# PARSING LOGIC against the documented schema, not real NASA content)
# ==============================================================
if __name__ == '__main__':
    import tempfile

    if not _HAS_SCIPY:
        print("scipy not installed -- skipping self-test (pip install scipy).")
    else:
        from scipy.io import savemat

        with tempfile.TemporaryDirectory() as tmp:
            # Build a synthetic .mat matching the REAL documented schema:
            # struct array of cycles, each with type/ambient_temperature/data
            cycle_dtype = np.dtype([
                ('type', 'O'), ('ambient_temperature', 'O'),
                ('time', 'O'), ('data', 'O')
            ])
            n_cycles = 5
            cycles = np.zeros((1, n_cycles), dtype=cycle_dtype)
            for i in range(n_cycles):
                cycles[0, i]['type'] = np.array(['charge'])
                cycles[0, i]['ambient_temperature'] = np.array([[24.0]])
                cycles[0, i]['time'] = np.array([[2026, 6, 18, 0, 0, 0]])
                cycles[0, i]['data'] = np.array([[1.0, 2.0, 3.0]])

            mat_struct = np.zeros((1, 1), dtype=[('cycle', 'O')])
            mat_struct[0, 0]['cycle'] = cycles
            savemat(os.path.join(tmp, 'B0005.mat'), {'B0005': mat_struct})

            loader = NASABatteryLoader(tmp)
            # load_all() will only find B0005 here, the rest are absent --
            # that's fine, it should load what's present and skip the rest.
            loaded = loader.load_all()
            print(f"Loaded: {loaded}")
            profile = loader.get_tambient_profile('B0005', n_steps=10)
            print(f"T_ambient profile (K): {profile[:3]} ... (len={len(profile)})")
            print(f"Expected ~297.15 K (24 degC + 273.15): "
                  f"{'PASS' if abs(profile[0] - 297.15) < 0.5 else 'FAIL'}")