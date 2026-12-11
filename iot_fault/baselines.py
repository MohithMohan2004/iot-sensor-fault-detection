"""Reference points for the neural models: what simple, classical methods achieve.

Detection
    chance / majority          what guessing scores (no model at all)
    RuleDetector               hand-set thresholds on flat runs, zeros, outliers,
                               noise-floor jumps and a hinge (ramp) fit; no training
    window_features + GBDT     classical ML: ~50 hand-crafted statistics per window
                               fed to gradient-boosted trees (scikit-learn)
    Isolation Forest           unsupervised: fit on healthy windows only, flags
                               anything unusual; says *that* something is wrong,
                               not what or where

Repair (given which sensor is faulty, what the fault is and when it started)
    hold_last                  carry the last good reading forward (LOCF)
    median_filter              rolling median over the faulty part
    ChronosRepair              pretrained Chronos foundation model, zero-shot: forecast
                               the faulty sensor from its healthy past, with the other
                               sensors as covariates (Chronos-2) or alone (Chronos-Bolt)
"""
import numpy as np

from .data import FAULT_TYPES
from .repair import _hampel_residual, _robust_sd

PREFIX = 16      # faults never start before T // 8 = 16 in this data


# --------------------------------------------------------------------------- features
def _trailing_run(y, value=None):
    """Length of the run of identical readings at the end of y (or of `value` only)."""
    v = y[-1]
    if value is not None and v != value:
        return 0
    eq = y[::-1] == v
    return int(np.argmin(eq)) if not eq.all() else len(y)


def _noise_sd(y):
    d2 = y[2:PREFIX + 2] - 2 * y[1:PREFIX + 1] + y[:PREFIX]
    return 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6) + 1e-6


def _hinge_score(y, others, t_grid):
    """Best log-likelihood gain from adding a ramp that starts at t0 to a smooth model of y
    (cubic trend + the other sensors). Returns (gain, ramp size / noise, t0)."""
    T = len(y)
    u = np.linspace(-1, 1, T)
    base = [np.ones(T), u, u ** 2, u ** 3]
    if others.shape[1]:
        z = (others - others.mean(0)) / (others.std(0) + 1e-6)
        base += list(z.T)
    B0 = np.stack(base, axis=1)
    rss0 = np.sum((y - B0 @ np.linalg.lstsq(B0, y, rcond=None)[0]) ** 2) + 1e-9
    t = np.arange(T)
    best = (0.0, 0.0, T)
    for t0 in t_grid:
        h = np.maximum(0, t - t0).astype(float)
        B = np.column_stack([B0, h])
        beta = np.linalg.lstsq(B, y, rcond=None)[0]
        rss = np.sum((y - B @ beta) ** 2) + 1e-9
        gain = T * np.log(rss0 / rss)
        if gain > best[0]:
            best = (gain, abs(beta[-1]) * (T - 1 - t0), t0)
    return best


def outlier_stats(y):
    """(largest outlier, number of outliers) against a 7-sample rolling median, in units of a
    robust noise scale. The MAD of the residual alone collapses to 0 on monotone stretches
    (the rolling median then equals the sample itself), so it is floored by a noise estimate
    from second differences."""
    r = _hampel_residual(y)
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    scale = max(_robust_sd(r), 1.4826 * np.median(np.abs(d2)) / np.sqrt(6), 1e-6)
    return np.max(np.abs(r)) / scale, float(np.sum(np.abs(r) > 6 * scale))


def sensor_stats(x, c, norm_mean, norm_std):
    """Hand-crafted statistics for sensor c of window x (T, C)."""
    T = x.shape[0]
    y = x[:, c].astype(np.float64)
    others = np.delete(x, c, axis=1).astype(np.float64)
    sd = y.std() + 1e-9
    nsd = _noise_sd(y)
    d1 = np.diff(y)
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    pre, post = np.mean(d2[:PREFIX] ** 2) + 1e-12, np.mean(d2[-48:] ** 2) + 1e-12
    out_max, out_n = outlier_stats(y)
    gain, ramp, _ = _hinge_score(y, others, range(PREFIX, T // 2 + 8, 8))
    # cross-sensor consistency: regress on the other sensors over the first half,
    # how much worse does the second half fit?
    half = T // 2
    B = np.column_stack([np.ones(T), (others - others.mean(0)) / (others.std(0) + 1e-6)])
    beta = np.linalg.lstsq(B[:half], y[:half], rcond=None)[0]
    res = y - B @ beta
    cross = np.log((np.mean(res[half:] ** 2) + 1e-9) / (np.mean(res[:half] ** 2) + 1e-9))
    dk = d1 - d1.mean()
    kurt = np.mean(dk ** 4) / (np.mean(dk ** 2) ** 2 + 1e-12)
    return [
        (y.mean() - norm_mean[c]) / norm_std[c],                 # level
        np.log(sd / norm_std[c]),                                 # spread
        (y[-PREFIX:].mean() - y[:PREFIX].mean()) / sd,           # end - start
        np.mean(y == 0),                                          # zeros
        _trailing_run(y) / T,                                     # flat line at the end
        _trailing_run(y, 0.0) / T,                                # zeros at the end
        np.mean(d1 == 0),                                         # share of unchanged steps
        out_max,                                                  # biggest outlier
        out_n,                                                    # outlier count
        np.log(post / pre),                                       # noise floor jump
        np.log(np.std(d2) / nsd + 1e-9),                          # noise vs healthy prefix
        np.polyfit(np.arange(T), y, 1)[0] * T / sd,               # linear slope
        np.log1p(gain), np.log1p(ramp / nsd),                     # ramp (drift) evidence
        cross,                                                    # breaks cross-sensor fit
        np.log(kurt),                                             # heavy-tailed steps
    ]


def window_features(X, norm_mean, norm_std):
    """(N, T, C) -> (N, F) hand-crafted features (per sensor, plus temp/humidity correlation)."""
    N, T, C = X.shape
    out = []
    for x in X:
        f = []
        for c in range(C):
            f += sensor_stats(x, c, norm_mean, norm_std)
        f.append(np.corrcoef(x[:, 0], x[:, 1])[0, 1] if C > 1 else 0.0)
        out.append(f)
    return np.nan_to_num(np.asarray(out, dtype=np.float64), nan=0.0, posinf=50, neginf=-50)


N_STATS = 16   # per sensor, in the order above


# --------------------------------------------------------------------------- rule detector
class RuleDetector:
    """Threshold rules, checked per sensor in order of how unambiguous they are:
    dropout > stuck > spike > noise > drift. The sensor with the strongest evidence wins."""

    RULES = ["dropout", "stuck", "spike", "noise", "drift"]

    def __init__(self, flat_min=4, spike_z=9.0, noise_ratio=2.5, drift_gain=40.0):
        # one threshold per rule (rows) and sensor (columns); calibrate() can raise them
        self.thr = np.array([[flat_min], [flat_min], [spike_z], [np.log(noise_ratio)], [drift_gain]],
                            dtype=float)

    @staticmethod
    def _evidence(F, C):
        N = len(F)
        S = F[:, :C * N_STATS].reshape(N, C, N_STATS)
        T = 128
        return np.stack([S[:, :, 5] * T,              # zeros at the end
                         S[:, :, 4] * T,              # flat line at the end
                         S[:, :, 7],                  # biggest outlier / robust sd
                         S[:, :, 9],                  # noise-floor jump
                         np.expm1(S[:, :, 12])])      # ramp fit gain

    def calibrate(self, F_healthy, C, false_alarm=0.005):
        """Classical false-alarm control: raise each threshold so that it fires on at most
        `false_alarm` of healthy windows, separately per sensor (vibration's fast sine looks
        'spiky' to a rolling median, pressure is smooth, ...). Uses healthy data only."""
        ev = self._evidence(F_healthy, C)                                     # (5, N, C)
        q = np.quantile(ev, 1 - false_alarm, axis=1)                         # (5, C)
        self.thr = np.maximum(np.broadcast_to(self.thr, q.shape), q)
        return self

    def predict_features(self, F, C):
        """Uses the columns of window_features, so features are computed once."""
        ev = self._evidence(F, C)
        thr = np.broadcast_to(self.thr, (len(self.RULES), C))
        N = len(F)
        pt = np.zeros(N, dtype=np.int64)
        ps = np.zeros(N, dtype=np.int64)
        for r, name in enumerate(self.RULES):
            hit = (ev[r] >= thr[r]) & (pt == 0)[:, None]
            any_hit = hit.any(1)
            margin = np.where(hit, ev[r] / (thr[r] + 1e-9), -np.inf)       # strongest relative evidence
            best = margin.argmax(1)
            pt[any_hit], ps[any_hit] = FAULT_TYPES.index(name), best[any_hit] + 1
        return pt, ps


# --------------------------------------------------------------------------- simple repairs
def hold_last(col, onset):
    out = col.copy()
    out[onset:] = col[onset - 1]
    return out


def median_filter(col, onset, k=9):
    out = col.copy()
    pad = np.pad(col, k // 2, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
    out[onset:] = med[onset:]
    return out


def repair_simple(X, type_idx, sensor_idx, onset, method):
    """Apply a simple repair column-wise; windows called healthy are left alone."""
    fn = {"hold_last": hold_last, "median_filter": median_filter}[method]
    out = X.copy()
    T = X.shape[1]
    for i in np.where((type_idx != 0) & (sensor_idx != 0))[0]:
        s = sensor_idx[i] - 1
        out[i, :, s] = fn(X[i, :, s], int(np.clip(onset[i], PREFIX, T - 1)))
    return out


# --------------------------------------------------------------------------- Chronos (pretrained)
class ChronosRepair:
    """Zero-shot repair with a pretrained Chronos model: forecast the faulty sensor from the
    onset on, using only its healthy past (and, for Chronos-2, the other sensors as
    covariates known over the whole window). Uses the median forecast."""

    def __init__(self, model_id="amazon/chronos-2", covariates=True):
        import torch
        from chronos import BaseChronosPipeline
        torch.set_grad_enabled(False)
        self.pipe = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu",
                                                        dtype=torch.float32)
        self.model_id = model_id
        self.covariates = covariates and "chronos-2" in model_id
        self.names = None

    def _forecast_group(self, X, idx, sensor, onset):
        """Windows in idx share the same onset, so one batched call."""
        T = X.shape[1]
        h = T - onset
        if self.covariates:
            inputs = []
            for i in idx:
                cov_cols = [c for c in range(X.shape[2]) if c != sensor[i]]
                inputs.append({
                    "target": X[i, :onset, sensor[i]].astype(np.float32),
                    "past_covariates": {f"c{j}": X[i, :onset, c].astype(np.float32)
                                        for j, c in enumerate(cov_cols)},
                    "future_covariates": {f"c{j}": X[i, onset:, c].astype(np.float32)
                                          for j, c in enumerate(cov_cols)},
                })
            preds = self.pipe.predict(inputs, prediction_length=h)
        else:
            import torch
            ctx = torch.from_numpy(np.stack([X[i, :onset, sensor[i]] for i in idx]).astype(np.float32))
            preds = self.pipe.predict(ctx, prediction_length=h)
        return [self._median(p) for p in preds]

    def _median(self, p):
        p = np.asarray(p.cpu() if hasattr(p, "cpu") else p).squeeze()
        # (quantiles, h) -> middle quantile; (h,) -> as is
        if p.ndim == 2:
            return p[p.shape[0] // 2]
        return p

    def repair(self, X, type_idx, sensor_idx, onset):
        out = X.copy()
        T = X.shape[1]
        todo = np.where((type_idx != 0) & (sensor_idx != 0))[0]
        sens = sensor_idx - 1
        on = np.clip(onset, PREFIX, T - 1)
        spike = FAULT_TYPES.index("spike")
        for o in np.unique(on[todo]):
            idx = todo[on[todo] == o]
            for i, f in zip(idx, self._forecast_group(X, idx, sens, int(o))):
                f = f[:T - o]
                if type_idx[i] == spike:
                    # spikes sit between good readings: only replace those far off the forecast
                    obs = X[i, o:, sens[i]]
                    r = obs - f
                    f = np.where(np.abs(r) > 4 * _robust_sd(r), f, obs)
                out[i, o:, sens[i]] = f
        return out
