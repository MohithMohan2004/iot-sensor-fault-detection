"""A realistic, *unseen* test set: what the models would meet on real deployed IoT nodes.

The training data (data.py) is deliberately simple: one sine cycle plus a random walk, a
machine vibrating at one frequency, Gaussian noise, and five clean-cut faults starting in
the first half of the window. Nothing here is used for training. It exists to measure how
the models behave on data that looks like the real thing.

Each window is 128 consecutive readings of the same four sensors (temperature degC,
relative humidity %, pressure hPa, vibration g), from a simulated node at one of four
kinds of site, sampled every 1, 5, 10 or 15 minutes, starting at a random moment of the
year. What it adds over data.py:

  physics and hidden structure
    * seasonal + asymmetric diurnal temperature cycle, multi-day weather (OU process),
      passing fronts (pressure falls, temperature drops, humidity rises together), rain
    * humidity computed from a dew-point process (Magnus formula): nonlinear, coupled to
      temperature, saturating at 100 %; the RH sensor lags (first-order response)
    * pressure from site altitude (800-1030 hPa, training saw ~1000-1025), synoptic
      systems and the semidiurnal atmospheric tide
    * office: thermostat with hysteresis, schedules (weekday / weekend, night setback),
      occupancy heat and moisture, HVAC fan vibration
    * factory: shift schedule, machine start/stop with start-up transient, load
      fluctuation, machine heat, slow bearing wear raising vibration
    * cold room: compressor cycling (saw-tooth temperature), defrost cycles, door
      openings; vibration on only while the compressor runs
    * outdoor: wind-driven vibration of the mast, gusty
  sensor behaviour
    * per-device calibration offset, quantisation (0.0625 / 0.1 degC, 0.1 / 1 %RH, ...),
      coloured noise, occasional repeated sample (gateway hold)
  hard negatives
    * healthy windows with legitimate events that look a bit like faults: defrost spike,
      door opening, rain, machine start/stop, front passage, fog (RH flat at 100 %)
  realistic faults (same six classes as training, more varied)
    stuck    frozen value; or frozen with +-1 LSB flicker
    drift    linear or saturating (exponential) offset, in physical units; or gain drift
    spike    isolated or clustered (EMI bursts), one- or two-sided
    noise    higher floor; intermittent bursts (loose connector); heavy-tailed
    dropout  constant 0; device error code (85 degC power-on value of a DS18B20, -40,
             0 %, 0 hPa); or intermittent (link flapping)
  onsets from step 16 to 112 (training: 16 to 63), so some faults are very short.

Labels match data.py (fault_type, fault_sensor) plus metadata for breakdowns.
"""
import numpy as np

from .data import FAULT_TYPES, SENSORS, WINDOW

SITES = ["office", "outdoor", "factory", "cold_room"]
INTERVALS = [1, 5, 10, 15]                         # minutes between readings
SUBTYPES = {
    "stuck": ["frozen", "frozen_flicker"],
    "drift": ["linear", "saturating", "gain"],
    "spike": ["isolated", "burst", "one_sided"],
    "noise": ["floor", "intermittent", "heavy_tailed"],
    "dropout": ["zero", "error_code", "intermittent"],
}
EVENTS = ["none", "defrost", "door", "rain", "machine_switch", "front", "fog"]
QUANT = {"temperature": [0.0625, 0.1], "humidity": [0.1, 1.0], "pressure": [0.01, 0.1],
         "vibration": [0.001, 0.01]}
# physical drift sizes per sensor (min, max)
DRIFT = np.array([[0.4, 3.0], [2.0, 12.0], [0.5, 4.0], [0.05, 0.6]])
ERROR_CODES = [[85.0, -40.0, -127.0], [0.0, 100.0], [0.0], [0.0]]


# --------------------------------------------------------------------------- helpers
def _ou(rng, n, dt, tau, sd, x0=None):
    """Ornstein-Uhlenbeck path with time constant tau (minutes), stationary sd."""
    a = np.exp(-dt / tau)
    x = np.empty(n)
    x[0] = rng.normal(0, sd) if x0 is None else x0
    eps = rng.normal(0, sd * np.sqrt(1 - a * a), n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + eps[i]
    return x


def _pink(rng, n, sd):
    """Cheap 1/f-ish noise: sum of OU processes at a few time scales."""
    out = sum(_ou(rng, n, 1.0, tau, 1.0) for tau in (1.0, 4.0, 16.0))
    return sd * out / (out.std() + 1e-9)


def _sat_vp(t):
    return 6.112 * np.exp(17.62 * t / (243.12 + t))


def _rh(temp, dew):
    return np.clip(100.0 * _sat_vp(np.minimum(dew, temp)) / _sat_vp(temp), 0.0, 100.0)


def _lag(x, dt, tau):
    """First-order sensor response."""
    if tau <= 0:
        return x
    a = 1 - np.exp(-dt / tau)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def _sigmoid_step(t, t0, width):
    return 1.0 / (1.0 + np.exp(-(t - t0) / max(width, 1e-3)))


# --------------------------------------------------------------------------- one healthy window
def _healthy(rng, site, dt):
    T = WINDOW
    t = rng.uniform(0, 365 * 1440) + dt * np.arange(T)            # minutes since 1 Jan
    hour = (t / 60.0) % 24
    doy = t / 1440.0
    dow = (doy.astype(int)) % 7                                    # 5, 6 = weekend
    weekday = dow < 5
    meta = {"event": "none"}

    # ---------------- outdoor climate (drives every site)
    lat_amp = rng.uniform(3, 14)                                   # seasonal amplitude
    t_mean = rng.uniform(2, 24)
    season = t_mean - lat_amp * np.cos(2 * np.pi * (doy - 20) / 365)
    cloud = np.clip(0.5 + _ou(rng, T, dt, 600, 0.3), 0, 1)
    d_amp = rng.uniform(3, 8) * (1 - 0.6 * cloud)
    diurnal = d_amp * (0.8 * np.cos(2 * np.pi * (hour - 15) / 24) + 0.2 * np.cos(4 * np.pi * (hour - 13) / 24))
    weather = _ou(rng, T, dt, rng.uniform(2, 4) * 1440, rng.uniform(1.5, 3.5))
    t_out = season + diurnal + weather
    dew_out = t_out - rng.uniform(2, 12) + _ou(rng, T, dt, 1440, 1.5)

    altitude = rng.choice([rng.uniform(0, 150), rng.uniform(150, 1800)], p=[0.6, 0.4])
    p_base = 1013.25 * np.exp(-altitude / 8434) + rng.normal(0, 3)
    pressure = p_base + _ou(rng, T, dt, 2.5 * 1440, rng.uniform(4, 9)) \
        + rng.uniform(0.4, 1.2) * np.cos(2 * np.pi * (hour - 10) / 12)

    # legitimate events (shared by sites where they make sense)
    span = dt * T
    ev_t = t[0] + rng.uniform(0.15, 0.85) * span

    def front():
        s = _sigmoid_step(t, ev_t, rng.uniform(20, 120))
        return s

    if site == "outdoor":
        temp, dew = t_out.copy(), dew_out.copy()
        r = rng.random()
        if r < 0.12:
            meta["event"] = "front"
            s = front()
            pressure -= rng.uniform(3, 10) * s
            temp -= rng.uniform(2, 7) * s
            dew = np.where(s > 0.5, np.maximum(dew, temp - rng.uniform(0, 2)), dew)
        elif r < 0.24:
            meta["event"] = "rain"
            s = _sigmoid_step(t, ev_t, rng.uniform(5, 30)) * (1 - _sigmoid_step(t, ev_t + rng.uniform(60, 400), 30))
            temp -= rng.uniform(1, 4) * s
            dew = dew + (temp - dew) * s
        elif r < 0.30 and np.mean(t_out - dew_out) < 5:
            meta["event"] = "fog"
            dew = np.maximum(dew, temp + rng.uniform(0, 1))
        wind = np.abs(_ou(rng, T, dt, 60, 1)) * rng.uniform(0.02, 0.2)
        vib = wind * rng.standard_normal(T) + 0.3 * wind * np.sin(2 * np.pi * rng.uniform(0.1, 0.45) * np.arange(T))
        rh_tau = rng.uniform(3, 12)

    elif site == "office":
        occupied = weekday & (hour >= 8) & (hour < 18)
        sp = np.where(occupied, rng.uniform(21, 23.5), rng.uniform(16, 19))
        tau_b = rng.uniform(180, 600)                              # building time constant (min)
        heat_q = rng.uniform(0.05, 0.15)                           # degC / min when heating
        # thermostat with hysteresis, simulated minute by minute, read every dt minutes
        temp = np.empty(T)
        cur = sp[0] + rng.normal(0, 0.5)
        on = cur < sp[0]
        temp[0] = cur
        for i in range(1, T):
            for _ in range(dt):
                on = (cur < sp[i] - 0.4) or (on and cur < sp[i] + 0.4)
                cur += (t_out[i] - cur) / tau_b + (heat_q if on else 0.0) + (0.005 if occupied[i] else 0.0)
            temp[i] = cur
        # indoor dew point: outdoor air plus moisture from people
        dew = np.minimum(dew_out, 12) + occupied * rng.uniform(1, 4) + _ou(rng, T, dt, 240, 0.5)
        if rng.random() < 0.12:
            meta["event"] = "door"
            s = np.exp(-np.clip(t - ev_t, 0, None) / rng.uniform(10, 40)) * (t >= ev_t)
            temp += (t_out - temp) * 0.3 * s
        fan = occupied.astype(float)
        vib = fan * rng.uniform(0.05, 0.3) * (np.sin(2 * np.pi * rng.uniform(0.05, 0.45) * np.arange(T))
                                              + 0.4 * rng.standard_normal(T)) + rng.normal(0, 0.01, T)
        rh_tau = rng.uniform(3, 12)

    elif site == "factory":
        shift = weekday & (hour >= rng.uniform(5, 7)) & (hour < rng.uniform(20, 23))
        stop = rng.random() < 0.15
        if stop:
            meta["event"] = "machine_switch"
            k = int(rng.uniform(0.2, 0.8) * T)
            shift = shift.copy()
            shift[k:] = ~shift[k]                                  # unplanned start or stop
        run = shift.astype(float)
        heat = _lag(run * rng.uniform(1, 5), dt, rng.uniform(60, 240))
        temp = 0.4 * t_out + 0.6 * rng.uniform(16, 22) + heat
        dew = np.minimum(dew_out, temp - 3) + _ou(rng, T, dt, 240, 0.5)
        f = rng.uniform(0.02, 0.45)
        amp = rng.uniform(0.3, 2.5) * (1 + 0.15 * _ou(rng, T, dt, 30, 1)) \
            * (1 + rng.uniform(0, 0.3) * np.arange(T) / T)        # bearing wear: slow rise
        start = np.diff(run, prepend=run[0]) > 0
        transient = np.convolve(start.astype(float), np.exp(-np.arange(6) / 1.5) * 2.0)[:T]
        ph = 2 * np.pi * f * np.arange(T) + rng.uniform(0, 2 * np.pi)
        vib = run * amp * (np.sin(ph) + 0.3 * np.sin(2 * ph + 1) + 0.15 * rng.standard_t(4, T)) \
            + transient * amp + rng.normal(0, 0.02, T)
        rh_tau = rng.uniform(3, 12)

    else:  # cold_room
        sp = rng.uniform(1, 5)
        band = rng.uniform(0.6, 1.5)
        cool, warm = rng.uniform(0.05, 0.2), rng.uniform(0.01, 0.04)     # degC / min
        temp = np.empty(T)
        comp = np.empty(T)
        temp[0] = sp + rng.uniform(-band, band) / 2
        on = rng.random() < 0.5
        defrost_every = rng.uniform(6, 8) * 60
        defrost_len = rng.uniform(20, 35)
        # compressor with hysteresis and timed defrost, simulated minute by minute
        cur = temp[0]
        for i in range(T):
            ran = 0
            for m in range(dt if i else 1):
                tm = t[i] - dt + m + 1 if i else t[0]
                in_def = (tm % defrost_every) < defrost_len
                on = (cur > sp + band / 2) or (on and cur > sp - band / 2)
                if in_def:
                    cur += 0.3 if cur < sp + 9 else 0.0
                elif on:
                    cur -= cool
                    ran += 1
                else:
                    cur += warm
                if i == 0:
                    break
            temp[i] = cur
            comp[i] = float(ran > 0)
        if ((t % defrost_every) < defrost_len).any():
            meta["event"] = "defrost"
        if rng.random() < 0.15:
            meta["event"] = "door"
            s = np.exp(-np.clip(t - ev_t, 0, None) / rng.uniform(5, 20)) * (t >= ev_t)
            temp += rng.uniform(2, 6) * s
        dew = temp - rng.uniform(0.5, 3) + _ou(rng, T, dt, 120, 0.4)
        vib = comp * rng.uniform(0.1, 0.8) * (np.sin(2 * np.pi * rng.uniform(0.05, 0.45) * np.arange(T))
                                              + 0.3 * rng.standard_normal(T)) + rng.normal(0, 0.01, T)
        rh_tau = rng.uniform(3, 12)

    rh = _lag(_rh(temp, dew), dt, rh_tau)
    X = np.stack([temp, rh, pressure, vib], axis=1)

    # ---------------- sensor behaviour
    X[:, 0] += rng.normal(0, 0.3) + _pink(rng, T, rng.uniform(0.03, 0.12))
    X[:, 1] += rng.normal(0, 1.5) + _pink(rng, T, rng.uniform(0.2, 0.8))
    X[:, 2] += _pink(rng, T, rng.uniform(0.03, 0.15))
    X[:, 1] = np.clip(X[:, 1], 0, 100)
    q = np.array([rng.choice(QUANT[s]) for s in SENSORS])
    X = np.round(X / q) * q
    hold = rng.random(T) < 0.005                                   # gateway repeats a sample
    for i in np.where(hold)[0]:
        if i:
            X[i] = X[i - 1]
    meta["quant"] = q
    return X.astype(np.float32), meta


# --------------------------------------------------------------------------- faults
def _inject(rng, x, fault, s, q):
    T = len(x)
    onset = int(rng.integers(16, 113))
    seg = x[onset:, s].copy()
    n = len(seg)
    sd = max(float(np.std(x[:onset, s])), 5 * q[s], 1e-3)          # what "normal" variation looks like
    sub = rng.choice(SUBTYPES[fault])
    mag = None
    if fault == "stuck":
        seg[:] = seg[0]
        if sub == "frozen_flicker":
            seg += q[s] * rng.integers(-1, 2, n) * (rng.random(n) < 0.3)
    elif fault == "drift":
        sign = rng.choice([-1, 1])
        mag = rng.uniform(*DRIFT[s])
        ramp = np.linspace(0, 1, n)
        if sub == "linear":
            seg += sign * mag * ramp
        elif sub == "saturating":
            seg += sign * mag * (1 - np.exp(-ramp * rng.uniform(2, 6)))
        else:                                                      # gain: deviation from the mean grows
            mu = x[:onset, s].mean()
            g = 1 + rng.uniform(0.1, 0.5) * ramp
            seg = mu + (seg - mu) * g + sign * mag * 0.3 * ramp
    elif fault == "spike":
        k = int(rng.integers(1, 9))
        idx = rng.choice(n, size=min(k, n), replace=False)
        if sub == "burst":
            idx = np.unique(np.clip(np.concatenate([idx, idx + 1, idx + 2]), 0, n - 1))
        sgn = np.ones(len(idx)) if sub == "one_sided" else rng.choice([-1, 1], len(idx))
        seg[idx] += sgn * rng.uniform(3, 15, len(idx)) * sd
    elif fault == "noise":
        lvl = rng.uniform(0.7, 3.0) * sd
        if sub == "floor":
            seg += rng.normal(0, lvl, n)
        elif sub == "intermittent":
            on = (_ou(rng, n, 1.0, 6.0, 1.0) > 0.3).astype(float)
            seg += on * rng.normal(0, 2 * lvl, n)
        else:
            seg += lvl * 0.6 * rng.standard_t(2, n)
    elif fault == "dropout":
        if sub == "zero":
            seg[:] = 0.0
        elif sub == "error_code":
            seg[:] = rng.choice(ERROR_CODES[s])
        else:
            lost = rng.random(n) < rng.uniform(0.3, 0.7)
            lost[0] = True
            seg[lost] = 0.0
    x = x.copy()
    x[onset:, s] = seg
    return x, onset, str(sub), sd


# --------------------------------------------------------------------------- dataset
def generate_realistic(n_samples, normal_frac=0.6, seed=2026):
    """Return a dict: X, clean (N, T, C) float32; y_type, y_sensor (N,); and metadata arrays
    site, interval, event, subtype, onset (T = healthy)."""
    rng = np.random.default_rng(seed)
    C = len(SENSORS)
    out = {k: [] for k in ["X", "clean", "y_type", "y_sensor", "site", "interval", "event",
                           "subtype", "onset"]}
    for _ in range(n_samples):
        site = SITES[rng.integers(len(SITES))]
        dt = INTERVALS[rng.integers(len(INTERVALS))]
        clean, meta = _healthy(rng, site, dt)
        x, ft, s, onset, sub = clean, 0, 0, WINDOW, "none"
        if rng.random() >= normal_frac:
            ft = int(rng.integers(1, len(FAULT_TYPES)))
            si = int(rng.integers(0, C))
            x, onset, sub, _ = _inject(rng, clean, FAULT_TYPES[ft], si, meta["quant"])
            s = si + 1
        for k, v in [("X", x), ("clean", clean), ("y_type", ft), ("y_sensor", s), ("site", site),
                     ("interval", dt), ("event", meta["event"]), ("subtype", sub), ("onset", onset)]:
            out[k].append(v)
    res = {k: np.asarray(v) for k, v in out.items()}
    res["X"] = res["X"].astype(np.float32)
    res["clean"] = res["clean"].astype(np.float32)
    res["y_type"] = res["y_type"].astype(np.int64)
    res["y_sensor"] = res["y_sensor"].astype(np.int64)
    return res


# --------------------------------------------------------------------------- 70 / 30 split
REAL_DATA = "data/realistic_10k.npz"
REAL_SPLIT = "data/realistic_split.npz"


def make_realistic_split(n=10000, seed=2026, test_frac=0.3, val_frac=0.15, path=REAL_DATA,
                         split_path=REAL_SPLIT):
    """Generate n realistic windows and split them 70 / 30 (train / test), stratified by
    fault type. A share val_frac of the 70 % is held out for choosing the best epoch, so
    the 30 % test part is never used for training or model selection."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d = generate_realistic(n, seed=seed)
    np.savez_compressed(path, **d)
    rng = np.random.default_rng(seed + 1)
    train, test, val = [], [], []
    for k in range(len(FAULT_TYPES)):
        idx = rng.permutation(np.where(d["y_type"] == k)[0])
        n_test = int(round(test_frac * len(idx)))
        tr = idx[n_test:]
        n_val = int(round(val_frac * len(tr)))
        test.append(idx[:n_test])
        val.append(tr[:n_val])
        train.append(tr[n_val:])
    split = {k: np.sort(np.concatenate(v)) for k, v in [("train", train), ("val", val), ("test", test)]}
    np.savez(split_path, **split)
    return split


def load_realistic(part, path=REAL_DATA, split_path=REAL_SPLIT):
    """part: 'train' (70 % minus validation), 'val', 'train_full' (all of the 70 %) or 'test' (30 %).
    Returns the data dict restricted to that part (X, clean, y_type, y_sensor, metadata)."""
    import os
    if not (os.path.exists(path) and os.path.exists(split_path)):
        make_realistic_split(path=path, split_path=split_path)
    d = dict(np.load(path))
    s = np.load(split_path)
    idx = np.sort(np.concatenate([s["train"], s["val"]])) if part == "train_full" else s[part]
    return {k: v[idx] for k, v in d.items()}
