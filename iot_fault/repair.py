"""Repair a faulty sensor channel once FaultNet has said what is wrong with it.

Each fault type gets its own fix, but they share one idea: build a model of what
the healthy sensor *should* read, then use it wherever the readings can't be trusted.
The model is picked automatically from a small library: polynomials, a harmonic
(sine) fit for machine vibration, and a regression on the other sensors on the same
node (temperature and humidity move together, so one can stand in for the other).

    stuck / dropout : find where the flat line starts, predict the signal beyond it
    spike           : flag outliers with a Hampel filter, interpolate across them
    drift           : fit the natural signal plus a ramp, then subtract the ramp
    noise           : find where the noise floor jumps, replace that part with the fitted signal

Only the faulty sensor's column is touched, and only from the point where it
went bad; everything before that is kept as measured.
"""
import numpy as np

from .data import FAULT_TYPES

MIN_CLEAN = 12                           # onsets are always >= T//8 = 16 samples in
FREQS = np.arange(0.04, 0.2201, 0.004)   # cycles/sample searched by the harmonic model


# ---------------------------------------------------------------- model library
def _trend(T):
    return np.linspace(-1, 1, T)


def _harmonic(T, f):
    t = np.arange(T)
    cols = [np.ones(T), _trend(T)]
    for h in (1, 2):
        cols += [np.sin(2 * np.pi * f * h * t), np.cos(2 * np.pi * f * h * t)]
    return np.stack(cols, axis=1)


def _candidates(T, others, extrapolating):
    """name -> design matrix (T, k) of possible 'healthy signal' models."""
    u = _trend(T)
    degs = (0, 1) if extrapolating else (0, 1, 2, 3)   # high-order polynomials blow up outside the data
    cands = {f"poly{d}": np.stack([u ** k for k in range(d + 1)], axis=1) for d in degs}
    if others.shape[1]:
        z = (others - others.mean(0)) / (others.std(0) + 1e-6)
        ones = np.ones(T)
        for j in range(z.shape[1]):
            cands[f"cross{j}"] = np.column_stack([ones, z[:, j]])
        cands["cross_all"] = np.column_stack([ones, z])
    for f in FREQS:
        cands[f"harm{f:.3f}"] = _harmonic(T, f)
    return cands


def _wls(B, y, w):
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(B * sw[:, None], y * sw, rcond=None)[0]
    return beta, float(np.sum(w * (y - B @ beta) ** 2))


def _bic(rss, n, k):
    return n * np.log(rss / n + 1e-9) + k * np.log(n)


def _noise_sd(y):
    """Sensor noise level, read off the first (always healthy) samples via 2nd differences."""
    d2 = y[2:MIN_CLEAN + 4] - 2 * y[1:MIN_CLEAN + 3] + y[:MIN_CLEAN + 2]
    return 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6) + 1e-9


def _best_fit(cands, y, w, extra=None, noise_sd=None):
    """Weighted fit of every candidate (optionally with extra columns); best by BIC.

    Flexible own-history models (polynomials, sines) can soak up part of a fault such as a
    drift ramp, and still win on BIC. A regression on the *other* sensors can't, so if one
    explains everything except sensor noise (residual <= 4x noise_sd), prefer it.
    """
    w = w / w[w > 0].mean()
    n = int((w > 0).sum())
    best = best_cross = None
    for name, B in cands.items():
        if extra is not None:
            B = np.column_stack([B, extra])
        if n < B.shape[1] + 3:
            continue
        beta, rss = _wls(B, y, w)
        fit = (_bic(rss, n, B.shape[1]), name, B, beta, rss, n)
        if best is None or fit[0] < best[0]:
            best = fit
        if name.startswith("cross") and (best_cross is None or fit[0] < best_cross[0]):
            best_cross = fit
    if best_cross is not None and noise_sd is not None and np.sqrt(best_cross[4] / n) <= 4 * noise_sd:
        return best_cross
    return best


# ---------------------------------------------------------------- stuck / dropout
def _flat_run_start(y, zero_only):
    """Index where the trailing flat line begins, or None."""
    v = y[-1]
    if zero_only and v != 0:
        return None
    i = len(y) - 1
    while i > 0 and y[i - 1] == v:
        i -= 1
    return i if len(y) - i >= 4 else None


def _best_harmonic(T, y, idx):
    """Frequency whose 2-harmonic sine fit best explains y[idx] (a single candidate, not 90)."""
    best = None
    for f in FREQS:
        B = _harmonic(T, f)[idx]
        if len(idx) < 2 * B.shape[1]:
            return None, None
        _, rss = _wls(B, y[idx], np.ones(len(idx)))
        if best is None or rss < best[0]:
            best = (rss, f)
    return _harmonic(T, best[1]), best[1]


def _clear_oscillation(y_prefix, B, f, noise):
    """In-sample rms of the sine fit if the prefix shows >= 2 full cycles, the sine fit reaches the noise floor, and a
    straight line is far worse; only then is it safe to extrapolate the sine far ahead."""
    m = len(y_prefix)
    if B is None or f * m < 2:
        return None
    rms = np.sqrt(_wls(B[:m], y_prefix, np.ones(m))[1] / m)
    rms_line = np.sqrt(_wls(B[:m, :2], y_prefix, np.ones(m))[1] / m)
    return rms if (rms <= 2 * noise and rms < 0.5 * rms_line) else None


def _beats_persistence(y, m, B):
    """Does model B, fitted without the last q trusted samples, predict them better than
    holding the value just before? Smooth signals correlate with anything over a short
    prefix, so a good in-sample fit alone proves little."""
    q = max(4, m // 3)
    fit_n = m - q
    beta = _wls(B[:fit_n], y[:fit_n], np.ones(fit_n))[0]
    err_model = np.mean((y[fit_n:m] - B[fit_n:m] @ beta) ** 2)
    err_last = np.mean((y[fit_n:m] - y[fit_n - 1]) ** 2)
    return err_model <= err_last


def _extrapolate(y, m, others):
    """Predict y[m:] from the trusted samples y[:m] (+ other sensors).

    Three cases, strongest evidence first:
      * a clear oscillation (machine vibration): extrapolate the sine fit
      * the other sensors explain y down to sensor noise *and* predict a held-out tail of the
        trusted data better than holding the last value: regress on them (they keep telling us
        what the signal does after this sensor went bad)
      * otherwise nothing predicts the future, so hold the last good value
    """
    T = len(y)
    noise = _noise_sd(y)
    cross = {}
    for name, B in _candidates(T, others, extrapolating=True).items():
        if name.startswith("cross"):
            cross[name] = (B, np.sqrt(_wls(B[:m], y[:m], np.ones(m))[1] / m))

    harm_B, harm_f = _best_harmonic(T, y, np.arange(m))
    harm_rms = _clear_oscillation(y[:m], harm_B, harm_f, noise)
    best_cross = min(cross, key=lambda k: cross[k][1]) if cross else None

    if harm_rms is not None and (best_cross is None or harm_rms < 0.5 * cross[best_cross][1]):
        B, clip = harm_B, True          # a real oscillation, clearly better than any cross fit
    elif best_cross is not None and cross[best_cross][1] <= 4 * noise \
            and _beats_persistence(y, m, cross[best_cross][0]):
        B, clip = cross[best_cross][0], False
    else:
        return np.full(T - m, y[m - 1])
    pred = B[m:] @ _wls(B[:m], y[:m], np.ones(m))[0]
    if clip:                            # blind extrapolation: keep it from running away
        lo, hi = y[:m].min(), y[:m].max()
        pad = 0.5 * (hi - lo) + 1e-6
        pred = np.clip(pred, lo - pad, hi + pad)
    return pred


def _repair_flatline(y, others, zero_only):
    start = _flat_run_start(y, zero_only)
    if start is None:
        return y
    # A stuck sensor froze at its last *good* reading (the first flat sample); a
    # dropout reads 0 from its first sample on, so that one is bad too.
    m = start if zero_only else start + 1
    if m < MIN_CLEAN:
        return y
    out = y.copy()
    out[m:] = _extrapolate(y, m, others)
    return out


# ---------------------------------------------------------------- spike
def _hampel_residual(y):
    """Residual from a 7-sample rolling median."""
    win = np.lib.stride_tricks.sliding_window_view(np.pad(y, 3, mode="edge"), 7)
    return y - np.median(win, axis=1)


def _robust_sd(r):
    return 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9


def _sine_residual(y):
    """Residual from a robustly fitted sine (+harmonic, trend): sees through fast oscillations."""
    T = len(y)
    idx = np.arange(T)
    for _ in range(3):                       # refit without the points that look like outliers
        B, _ = _best_harmonic(T, y, idx)
        if B is None:
            return None, None
        fit = B @ _wls(B[idx], y[idx], np.ones(len(idx)))[0]
        r = y - fit
        idx = np.where(np.abs(r) <= 5 * _robust_sd(r))[0]
    return r, fit


def _repair_spike(y):
    t = np.arange(len(y))
    r = _hampel_residual(y)
    r_sine, fit_sine = _sine_residual(y)
    # Whichever model leaves the smaller residual describes the healthy signal better.
    use_sine = r_sine is not None and _robust_sd(r_sine) < 0.7 * _robust_sd(r)
    if use_sine:
        r = r_sine
    bad = np.abs(r) > max(6 * _robust_sd(r), 1e-6)
    if not 0 < bad.sum() <= 10:
        return y
    out = y.copy()
    out[bad] = fit_sine[bad] if use_sine else np.interp(t[bad], t[~bad], y[~bad])
    return out


# ---------------------------------------------------------------- drift
def _repair_drift(y, others):
    T = len(y)
    t = np.arange(T)
    cands = _candidates(T, others, extrapolating=False)
    w = np.ones(T)
    sd = _noise_sd(y)

    def hinge(t0):
        return np.maximum(0, t - t0).astype(float)

    best = None
    for t0 in range(MIN_CLEAN, T // 2 + 8, 4):          # coarse onset search
        fit = _best_fit(cands, y, w, extra=hinge(t0), noise_sd=sd)
        if fit and (best is None or fit[0] < best[0][0]):
            best = (fit, t0)
    if best is None:
        return y
    (_, name, _, _, _, _), t0c = best
    refined = best[0]
    for t0 in range(max(MIN_CLEAN, t0c - 3), t0c + 4):  # refine with the winning model
        fit = _best_fit({name: cands[name]}, y, w, extra=hinge(t0), noise_sd=sd)
        if fit and fit[0] < refined[0]:
            refined, best = fit, (fit, t0)
    fit, t0 = best
    score, _, _, beta, rss, n = fit
    gamma = beta[-1]
    ramp_end = abs(gamma) * (T - 1 - t0)
    # Only trust it if the same model fits much better *with* the ramp than without it.
    B0 = cands[name]
    rss0 = _wls(B0, y, w)[1]
    if score > _bic(rss0, n, B0.shape[1]) - 10 or ramp_end < 3 * np.sqrt(rss / n):
        return y
    fixed = y - gamma * hinge(t0)
    # data.py ramps are at most ~6x the sensor's std; a bigger "ramp" is the fit going wrong.
    if ramp_end > 6.5 * fixed.std():
        return y
    return fixed


# ---------------------------------------------------------------- noise
def _repair_noise(y, others):
    T = len(y)
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]       # high-pass: ~ 6 * noise variance on a smooth signal
    ms = d2 ** 2 + 1e-12
    best_k, best_cost = None, np.inf
    for onset in range(MIN_CLEAN, T // 2 + 8):
        k = onset - 2                       # d2[i] first sees the fault at i = onset - 2
        cost = k * np.log(ms[:k].mean()) + (len(ms) - k) * np.log(ms[k:].mean())
        if cost < best_cost:
            best_k, best_cost = k, cost
    onset = best_k + 2
    pre, post = ms[:best_k].mean(), ms[best_k:].mean()
    if post < 4 * pre:                      # no clear jump in the noise floor
        return y
    # Weight samples by 1/variance so the clean part drives the fit, then replace the noisy part.
    w = np.where(np.arange(T) < onset, 1 / pre, 1 / post)
    fit = _best_fit(_candidates(T, others, extrapolating=False), y, w)
    if fit is None:
        return y
    _, _, B, beta, _, _ = fit
    out = y.copy()
    out[onset:] = (B @ beta)[onset:]
    return out


# ---------------------------------------------------------------- public API
def repair_window(x, fault_type, sensor):
    """Repair one window.

    x          : (T, C) readings
    fault_type : name from FAULT_TYPES ("normal" returns x unchanged)
    sensor     : 0-based column of the faulty sensor
    """
    if fault_type == "normal":
        return x.copy()
    y = x[:, sensor].astype(np.float64)
    others = np.delete(x, sensor, axis=1).astype(np.float64)
    if fault_type == "stuck":
        fixed = _repair_flatline(y, others, zero_only=False)
    elif fault_type == "dropout":
        fixed = _repair_flatline(y, others, zero_only=True)
    elif fault_type == "spike":
        fixed = _repair_spike(y)
    elif fault_type == "drift":
        fixed = _repair_drift(y, others)
    elif fault_type == "noise":
        fixed = _repair_noise(y, others)
    else:
        raise ValueError(f"unknown fault type {fault_type!r}")
    out = x.copy()
    out[:, sensor] = fixed
    return out


def repair_batch(X, type_idx, sensor_idx):
    """Repair every window using FaultNet's outputs.

    type_idx   : (N,) index into FAULT_TYPES
    sensor_idx : (N,) 0 = no fault, 1..C = faulty sensor (FaultNet's sensor head)
    """
    out = X.copy()
    for i in range(len(X)):
        if type_idx[i] != 0 and sensor_idx[i] != 0:
            out[i] = repair_window(X[i], FAULT_TYPES[type_idx[i]], sensor_idx[i] - 1)
    return out
