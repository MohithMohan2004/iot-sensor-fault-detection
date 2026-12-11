"""Synthetic multi-sensor IoT data with injected sensor faults.

Each sample is a window of shape (T, C): T timesteps from C sensors on one
IoT node. A window is either healthy, or one sensor develops a fault at a
random onset point and stays faulty until the end of the window.

Labels per window:
    fault_type   : index into FAULT_TYPES
    fault_sensor : 0 = none, 1..C = which sensor is faulty
"""
import numpy as np

SENSORS = ["temperature", "humidity", "pressure", "vibration"]
FAULT_TYPES = ["normal", "stuck", "drift", "spike", "noise", "dropout"]

WINDOW = 128


def _healthy_window(rng, T=WINDOW):
    """Generate correlated, realistic-looking healthy readings for one node."""
    t = np.arange(T)
    phase = rng.uniform(0, 2 * np.pi)
    period = rng.uniform(80, 400)          # slow environmental cycle
    cycle = np.sin(2 * np.pi * t / period + phase)

    # Slow random walk shared by environmental sensors (weather changes)
    walk = np.cumsum(rng.normal(0, 0.03, T))

    temp = rng.uniform(15, 35) + 4 * cycle + walk + rng.normal(0, 0.15, T)
    # humidity anti-correlated with temperature
    hum = rng.uniform(35, 70) - 6 * cycle - 1.5 * walk + rng.normal(0, 0.4, T)
    pres = rng.uniform(1000, 1025) + 0.8 * np.sin(2 * np.pi * t / (period * 2) + phase) \
        + rng.normal(0, 0.1, T)
    # vibration: machine with a running frequency + small harmonics
    f = rng.uniform(0.05, 0.2)
    amp = rng.uniform(0.5, 1.5)
    vib = amp * np.sin(2 * np.pi * f * t) + 0.3 * amp * np.sin(4 * np.pi * f * t) \
        + rng.normal(0, 0.1, T)

    return np.stack([temp, hum, pres, vib], axis=1).astype(np.float32)


def _inject_fault(x, fault, sensor, rng):
    """Inject `fault` into column `sensor` of window x (in place)."""
    T = x.shape[0]
    onset = rng.integers(T // 8, T // 2)
    seg = x[onset:, sensor]
    n = len(seg)
    scale = x[:, sensor].std() + 1e-3

    if fault == "stuck":            # sensor freezes at its last value
        seg[:] = seg[0]
    elif fault == "drift":          # slowly growing calibration offset
        sign = rng.choice([-1, 1])
        seg += sign * np.linspace(0, rng.uniform(2, 6) * scale, n)
    elif fault == "spike":          # sporadic large outliers
        k = rng.integers(2, 6)
        idx = rng.choice(n, size=k, replace=False)
        seg[idx] += rng.choice([-1, 1], k) * rng.uniform(4, 10, k) * scale
    elif fault == "noise":          # degraded signal, much higher noise floor
        seg += rng.normal(0, rng.uniform(1.0, 3.0) * scale, n)
    elif fault == "dropout":        # sensor returns 0 (lost connection)
        seg[:] = 0.0
    x[onset:, sensor] = seg
    return x


def generate_dataset(n_samples, normal_frac=0.4, seed=0, return_clean=False):
    """Return X (N, T, C) float32, y_type (N,), y_sensor (N,).

    With return_clean=True, also return the fault-free version of every window
    (the ground truth a repair stage should get back to) as a 4th array.
    """
    rng = np.random.default_rng(seed)
    C = len(SENSORS)
    X = np.empty((n_samples, WINDOW, C), dtype=np.float32)
    X_clean = np.empty_like(X) if return_clean else None
    y_type = np.zeros(n_samples, dtype=np.int64)
    y_sensor = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        x = _healthy_window(rng)
        if return_clean:
            X_clean[i] = x
        if rng.random() >= normal_frac:
            ft = rng.integers(1, len(FAULT_TYPES))
            s = rng.integers(0, C)
            x = _inject_fault(x, FAULT_TYPES[ft], s, rng)
            y_type[i], y_sensor[i] = ft, s + 1
        X[i] = x
    if return_clean:
        return X, y_type, y_sensor, X_clean
    return X, y_type, y_sensor


class Normalizer:
    """Per-sensor z-score normalisation fitted on training data."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, X):
        self.mean = X.reshape(-1, X.shape[-1]).mean(0)
        self.std = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        return self

    def __call__(self, X):
        return (X - self.mean) / self.std

    def state_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, d):
        return cls(np.array(d["mean"], np.float32), np.array(d["std"], np.float32))
