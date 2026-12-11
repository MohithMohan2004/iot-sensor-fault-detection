"""Generative transformers that detect a sensor fault *and* write out the corrected signal.

The models in model.py / popular.py are discriminative: a classification head
scores every label at once, and repair is a separate stage (repair.py,
repair_net.py). The two models here are generative. They *write* their answer
one token at a time, the way a language model writes text, and the same
decoder then keeps writing the clean readings of the broken sensor.

    FaultGPT   decoder-only, GPT-2 layout (pre-norm, causal, learned positions,
               LM head tied to the token embedding). One network, prompted for
               two tasks:
                 detect : <DET> x_0 .. x_31 <SEP>       -> writes  TYPE SENSOR ONSET
                          (x_i = a patch of 4 readings from all sensors)
                 repair : <REP> TYPE SENSOR  s_0 .. s_127 -> writes the clean reading
                          of the faulty sensor step by step, from a Gaussian per step
               In repair mode the step-t token holds everything measured up to t
               (all sensors, including the faulty one) and the clean value the model
               itself wrote at t-1. That makes it a learned causal filter: it can
               only look back, like a Kalman filter.

    FaultT5    encoder-decoder, T5 / BART layout (a denoising seq2seq model). The
               encoder reads the whole faulty window in both directions; the
               decoder cross-attends to it and writes
                 TYPE SENSOR  patch_0 .. patch_15
               where each patch is 8 clean readings of the faulty sensor. A copy
               gate per reading (pointer-generator, See et al. 2017) mixes the
               generated value with the measured one, so healthy readings pass
               through exactly and only bad ones are rewritten.

Both take raw readings (B, T, C) and keep their own normalisation in buffers,
so callers don't need the Normalizer. Readings are generated from a Gaussian
(mean, log-sigma) per step, so sampling gives many plausible repairs.

Units used for repair are the same as RepairNet's: subtract each sensor's mean
over the first CLEAN_PREFIX samples (always healthy in this data), divide by
that sensor's typical within-window std. NRMSE is close to RMSE in these units.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import conv_block
from .popular import window_features
from .repair_net import CLEAN_PREFIX, CLIP

LOGS_MIN, LOGS_MAX = -6.0, 3.0


def first_corrupted(X, clean, y_sensor):
    """First time step where the faulty sensor differs from its clean signal.

    X, clean : (N, T, C);  y_sensor : (N,) 0 = none, 1..C = faulty sensor.
    Returns (N,) int64, T for healthy windows ("no onset").
    """
    N, T, _ = X.shape
    onset = np.full(N, T, dtype=np.int64)
    for i in np.where(y_sensor > 0)[0]:
        s = y_sensor[i] - 1
        diff = np.nonzero(X[i, :, s] != clean[i, :, s])[0]
        onset[i] = diff[0] if len(diff) else T - 1
    return onset


# --------------------------------------------------------------------------- building blocks
class _Attention(nn.Module):
    """Multi-head attention on top of scaled_dot_product_attention.

    Set keep_attn = True to compute the weights explicitly and keep them in
    self.attn (B, heads, N, M), for plots.
    """

    def __init__(self, d, n_heads, dropout, causal):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.causal, self.dropout = causal, dropout
        self.keep_attn, self.attn = False, None

    def forward(self, x, mem=None, cache=None):
        """cache: dict holding past keys/values (self-attention only). The first call with an
        empty cache fills it (prefill); later calls add one token at a time."""
        B, N, d = x.shape
        src = x if mem is None else mem
        M = src.shape[1]
        q = self.q(x).view(B, N, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(src).view(B, M, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        causal = self.causal and mem is None
        if cache is not None and mem is None:
            if "k" in cache:
                if N != 1:
                    raise ValueError("cached decoding adds one token at a time")
                k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
                causal, M = False, k.shape[2]              # one new token may see every past one
            cache["k"], cache["v"] = k, v
        if self.keep_attn:
            s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
            if causal:
                s = s.masked_fill(torch.ones(N, M, dtype=torch.bool, device=x.device).triu(1), -1e9)
            a = s.softmax(-1)
            self.attn = a.detach()
            o = a @ v
        else:
            o = F.scaled_dot_product_attention(
                q, k, v, is_causal=causal, dropout_p=self.dropout if self.training else 0.0)
        return self.o(o.transpose(1, 2).reshape(B, N, d))


class _Block(nn.Module):
    """Pre-norm transformer block: (causal) self-attention, optional cross-attention, MLP."""

    def __init__(self, d, n_heads, dropout, causal, cross=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = _Attention(d, n_heads, dropout, causal)
        self.ln_x = nn.LayerNorm(d) if cross else None
        self.xattn = _Attention(d, n_heads, dropout, False) if cross else None
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem=None, cache=None):
        x = x + self.drop(self.attn(self.ln1(x), cache=cache))
        if self.xattn is not None:
            x = x + self.drop(self.xattn(self.ln_x(x), mem))
        return x + self.drop(self.mlp(self.ln2(x)))


class _CausalConv(nn.Module):
    """Residual conv over time that only looks back: (B, T, d) -> (B, T, d)."""

    def __init__(self, d, k=5):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, k)

    def forward(self, x):
        h = self.conv(F.pad(F.gelu(x).transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
        return x + h


class _GenBase(nn.Module):
    """Normalisation shared by both generative models (stored as buffers)."""

    def __init__(self, n_sensors, n_fault_types, max_len):
        super().__init__()
        self.C, self.K, self.T = n_sensors, n_fault_types, max_len
        self.register_buffer("norm_mean", torch.zeros(n_sensors))
        self.register_buffer("norm_std", torch.ones(n_sensors))
        self.register_buffer("rscale", torch.ones(n_sensors))

    def set_stats(self, norm_mean, norm_std, rscale):
        self.norm_mean.copy_(torch.as_tensor(norm_mean, dtype=torch.float32))
        self.norm_std.copy_(torch.as_tensor(norm_std, dtype=torch.float32))
        self.rscale.copy_(torch.as_tensor(rscale, dtype=torch.float32))

    # ---- repair units
    def offset(self, x):
        return x[:, :CLEAN_PREFIX].mean(dim=1, keepdim=True)                    # (B, 1, C)

    def to_units(self, x):
        """Raw (B, T, C) -> repair units, clamped."""
        return ((x - self.offset(x)) / self.rscale).clamp(-CLIP, CLIP)

    def column_to_raw(self, col, x, sensor):
        """Repair-unit column (B, T) of sensor (B,) 0-based -> raw units."""
        off = self.offset(x)[:, 0].gather(1, sensor[:, None])                   # (B, 1)
        return col * self.rscale[sensor][:, None] + off

    def column_units(self, x, sensor, clamp=True):
        u = (x - self.offset(x)) / self.rscale
        if clamp:
            u = u.clamp(-CLIP, CLIP)
        return u.gather(2, sensor[:, None, None].expand(-1, x.shape[1], 1))[..., 0]

    # ---- detection features: per sensor z-score, its diff, dataset level, repair units
    def det_features(self, x):
        B, T, C = x.shape
        xn = (x - self.norm_mean) / self.norm_std
        f = window_features(xn).permute(0, 3, 1, 2).reshape(B, T, 3 * C)      # (B, T, 3C)
        return torch.cat([f, self.to_units(x) / 5.0], dim=2)                     # (B, T, 4C)


def _gauss_nll(mu, logs, y):
    return logs + 0.5 * ((y - mu) / logs.exp()) ** 2


# --------------------------------------------------------------------------- FaultGPT
class FaultGPT(_GenBase):
    """Decoder-only generative transformer for fault detection and repair."""

    DET, REP, SEP = 0, 1, 2

    def __init__(self, n_sensors, n_fault_types, d_model=96, n_heads=4, n_layers=4,
                 max_len=128, det_patch=4, dropout=0.0):
        super().__init__(n_sensors, n_fault_types, max_len)
        C, K, T, d = n_sensors, n_fault_types, max_len, d_model
        self.det_patch = det_patch
        # vocabulary: 3 specials | K fault types | C+1 sensors (0 = none) | T+1 onsets (T = none)
        self.type_off = 3
        self.sensor_off = self.type_off + K
        self.onset_off = self.sensor_off + C + 1
        self.vocab = self.onset_off + T + 1
        self.tok = nn.Embedding(self.vocab, d)
        self.det_embed = nn.Linear(4 * C, d)
        # repair step: (measured value, its diff) per sensor + (own previous value, its diff, flag)
        self.rep_embed = nn.Linear(2 * C + 3, d)
        self.det_conv, self.rep_conv = _CausalConv(d), _CausalConv(d)
        # the detection prompt is read in patches of det_patch steps (32 tokens, not 128)
        self.det_pool = nn.Conv1d(d, d, det_patch, stride=det_patch)
        self.pos = nn.Parameter(torch.zeros(1, T + 4, d))
        self.blocks = nn.ModuleList(_Block(d, n_heads, dropout, causal=True) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, self.vocab, bias=False)
        self.lm_head.weight = self.tok.weight                                    # GPT-2 weight tying
        self.value_head = nn.Linear(d, 2)                                         # mean, log-sigma
        self.apply(self._init)
        nn.init.trunc_normal_(self.pos, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def _run(self, h, caches=None, pos=0):
        """caches: list with one dict per block for KV-cached decoding; pos = first position."""
        h = h + self.pos[:, pos:pos + h.shape[1]]
        for i, blk in enumerate(self.blocks):
            h = blk(h, cache=None if caches is None else caches[i])
        return self.ln_f(h)

    @staticmethod
    def _new_cache(n):
        return [{} for _ in range(n)]

    @staticmethod
    def _index_cache(caches, idx):
        return [{"k": c["k"][idx], "v": c["v"][idx]} for c in caches]

    def _special(self, idx, B):
        return self.tok(torch.full((B, 1), idx, dtype=torch.long, device=self.pos.device))

    # ---- detection
    def _det_prefix(self, x):
        B = x.shape[0]
        e = self.det_conv(self.det_embed(self.det_features(x)))
        e = self.det_pool(e.transpose(1, 2)).transpose(1, 2)
        return torch.cat([self._special(self.DET, B), e, self._special(self.SEP, B)], dim=1)

    def detect_logits(self, x, y_type, y_sensor, onset=None):
        """Teacher-forced logits for the three label tokens.

        Returns type (B, K), sensor (B, C+1), onset (B, T+1) logits; the onset step
        is read off the position after the SENSOR token.
        """
        pre = self._det_prefix(x)
        seq = torch.cat([pre, self.tok(self.type_off + y_type)[:, None],
                         self.tok(self.sensor_off + y_sensor)[:, None]], dim=1)
        h = self._run(seq)[:, -3:]
        logits = self.lm_head(h)
        return (logits[:, 0, self.type_off:self.sensor_off],
                logits[:, 1, self.sensor_off:self.onset_off],
                logits[:, 2, self.onset_off:])

    def forward(self, x):
        """Discriminative-style interface (type_logits, sensor_logits) via exact decoding,
        so evaluate.py-style code can call the model directly."""
        lt, ls, _ = self.decode(x, return_scores=True)
        return lt, ls

    @torch.no_grad()
    def decode(self, x, return_scores=False):
        """Write TYPE SENSOR ONSET. Type and sensor are decoded jointly and exactly
        (all K x (C+1) pairs are scored; the vocabulary is that small), then onset greedily.

        Returns type (B,), sensor (B,) 0..C, onset (B,) with T = none; or, with
        return_scores, the joint log-probabilities marginalised to type / sensor plus onset.
        """
        B = x.shape[0]
        pre = self._det_prefix(x)
        L = pre.shape[1]
        caches = self._new_cache(len(self.blocks))
        h = self._run(pre, caches)
        lp_type = self.lm_head(h[:, -1])[:, self.type_off:self.sensor_off].log_softmax(-1)   # (B, K)
        # sensor | type for every type: branch the KV cache K ways, one new token each
        rep = torch.arange(B, device=x.device).repeat_interleave(self.K)
        types = torch.arange(self.K, device=x.device).repeat(B)
        caches_k = self._index_cache(caches, rep)
        h = self._run(self.tok(self.type_off + types)[:, None], caches_k, pos=L)
        lp_sens = self.lm_head(h[:, -1])[:, self.sensor_off:self.onset_off].log_softmax(-1)
        joint = lp_type[:, :, None] + lp_sens.view(B, self.K, -1)                  # (B, K, C+1)
        flat = joint.view(B, -1).argmax(1)
        pt, ps = flat // joint.shape[2], flat % joint.shape[2]
        best = self._index_cache(caches_k, torch.arange(B, device=x.device) * self.K + pt)
        h = self._run(self.tok(self.sensor_off + ps)[:, None], best, pos=L + 1)
        lo = self.lm_head(h[:, -1])[:, self.onset_off:]
        if return_scores:
            return joint.logsumexp(2), joint.logsumexp(1), lo
        lo[:, self.T] = torch.where(pt == 0, lo[:, self.T], torch.full_like(lo[:, self.T], -1e9))
        return pt, ps, lo.argmax(1)

    # ---- repair
    def _rep_inputs(self, x, sensor, y_hist, start):
        """Step tokens for repair mode.

        y_hist : (B, T) the faulty sensor's history the model conditions on, in repair
                 units: measured before `start`, the model's own (or, in training, the
                 clean) values after. Step t sees y_hist[t-1] only.
        start  : (B,) first step the model must rewrite.
        """
        B, T, C = x.shape
        u = self.to_units(x)                                                      # (B, T, C)
        du = torch.diff(u, dim=1, prepend=u[:, :1])
        prev = torch.cat([y_hist[:, :1], y_hist[:, :-1]], dim=1)                 # y[t-1]
        dprev = torch.diff(prev, dim=1, prepend=prev[:, :1])
        flag = (torch.arange(T, device=x.device)[None] >= start[:, None]).float()
        return torch.cat([u, du, prev[..., None], dprev[..., None], flag[..., None]], dim=2)

    def _rep_prompt(self, fault_type, sensor):
        B = fault_type.shape[0]
        return torch.cat([self._special(self.REP, B), self.tok(self.type_off + fault_type)[:, None],
                          self.tok(self.sensor_off + sensor + 1)[:, None]], dim=1)

    def _rep_tokens(self, x, sensor, y_hist, start):
        return self.rep_conv(self.rep_embed(self._rep_inputs(x, sensor, y_hist, start)))

    def _value(self, h):
        o = self.value_head(h)
        return o[..., 0], o[..., 1].clamp(LOGS_MIN, LOGS_MAX)

    def repair_dist(self, x, fault_type, sensor, y_hist, start):
        """(mean, log-sigma) of the clean faulty-sensor reading at every step, each (B, T)."""
        e = self._rep_tokens(x, sensor, y_hist, start)
        h = self._run(torch.cat([self._rep_prompt(fault_type, sensor), e], dim=1))[:, 3:]
        return self._value(h)

    @torch.no_grad()
    def generate_repair(self, x, fault_type, sensor, start, sample=False, temperature=1.0):
        """Write the faulty sensor's clean readings from `start` on, one step at a time.

        x : raw (B, T, C);  fault_type (B,);  sensor (B,) 0-based;  start (B,)
        Returns (repaired raw column (B, T), sigma in raw units (B, T)).
        """
        B, T, C = x.shape
        y = self.column_units(x, sensor)                                          # measured
        sig = torch.zeros_like(y)
        t_first = int(start.min().clamp(max=T - 1))
        # Step t's token depends on y[:t] only, so earlier tokens never change once written:
        # prefill the prompt and the measured prefix, then add one token per step (KV cache).
        caches = self._new_cache(len(self.blocks))
        e = self._rep_tokens(x, sensor, y, start)
        self._run(torch.cat([self._rep_prompt(fault_type, sensor), e[:, :t_first]], dim=1), caches)
        for t in range(t_first, T):
            e = self._rep_tokens(x, sensor, y, start)          # cheap; only column t is used
            mu, logs = self._value(self._run(e[:, t:t + 1], caches, pos=3 + t)[:, 0])
            m, s = mu, logs.exp()
            val = m + temperature * s * torch.randn_like(m) if sample else m
            upd = start <= t
            y[:, t] = torch.where(upd, val, y[:, t])
            sig[:, t] = torch.where(upd, s, sig[:, t])
        return self.column_to_raw(y, x, sensor), sig * self.rscale[sensor][:, None]

    # ---- training loss
    def loss(self, x, y_type, y_sensor, onset, clean_col, label_noise=0.1, onset_jitter=8,
             tf_noise=0.3, tf_walk=0.1, sched_p=0.5):
        """Detection loss on every window + repair loss on the faulty ones.

        clean_col : (B, T) clean signal of the faulty sensor in repair units (any value
                    for healthy windows).

        Exposure bias: trained only on the clean history, the model learns to copy its
        previous value (a smooth signal barely changes in one step) and, when it then runs
        on its own output, small errors add up and it wanders off. Two remedies:
          * the history it conditions on is corrupted with jitter plus a random walk (the
            way free-running errors pile up), so it learns to re-anchor on the other
            sensors and on the measurement rather than trust its own past;
          * parallel scheduled sampling (Duckworth et al. 2019): a no-grad pass predicts
            every step, and a share sched_p of history steps is replaced by those
            predictions, so it also sees its own kind of mistakes.
        """
        lt, ls, lo = self.detect_logits(x, y_type, y_sensor)
        det = F.cross_entropy(lt, y_type) + F.cross_entropy(ls, y_sensor) \
            + 0.5 * F.cross_entropy(lo, onset)
        out = {"det": det}
        f = y_sensor > 0
        if f.any():
            xf, s, tgt = x[f], y_sensor[f] - 1, clean_col[f]
            ft = y_type[f]
            if label_noise:
                flip = torch.rand(len(ft), device=x.device) < label_noise
                ft = torch.where(flip, torch.randint_like(ft, 1, self.K), ft)
            # flag a few steps early sometimes, so a detector that is early isn't out of distribution
            start = (onset[f] - torch.randint(0, onset_jitter + 1, (len(ft),), device=x.device)) \
                .clamp(min=CLEAN_PREFIX)
            meas = self.column_units(xf, s)
            T = x.shape[1]
            after = torch.arange(T, device=x.device)[None] >= start[:, None]
            nb = len(ft)
            amp = lambda: torch.rand(nb, 1, device=x.device)               # per-window strength
            walk = (tf_walk * amp() * torch.randn_like(tgt) * after.float()).cumsum(1)
            hist = torch.where(after, tgt + tf_noise * amp() * torch.randn_like(tgt) + walk, meas)
            if sched_p:
                with torch.no_grad():
                    mu0, _ = self.repair_dist(xf, ft, s, hist, start)
                use = after & (torch.rand_like(tgt) < sched_p)
                hist = torch.where(use, mu0 + walk, hist)
            mu, logs = self.repair_dist(xf, ft, s, hist, start)
            w = after.float() + 0.1 * (~after).float()
            rep = (w * ((mu - tgt) ** 2 + 0.1 * _gauss_nll(mu, logs, tgt))).sum() / w.sum()
            out["rep"] = rep
        out["total"] = det + out.get("rep", 0.0)
        return out


# --------------------------------------------------------------------------- FaultT5
class FaultT5(_GenBase):
    """Encoder-decoder generative transformer for fault detection and repair."""

    BOS = 0

    def __init__(self, n_sensors, n_fault_types, d_model=96, n_heads=4, enc_layers=3,
                 dec_layers=3, max_len=128, enc_patch=4, dec_patch=8, dropout=0.0):
        super().__init__(n_sensors, n_fault_types, max_len)
        C, K, T, d = n_sensors, n_fault_types, max_len, d_model
        assert T % enc_patch == 0 and T % dec_patch == 0
        self.enc_patch, self.P, self.NP = enc_patch, dec_patch, T // dec_patch
        # encoder: conv stem at full resolution, then patches -> tokens
        self.stem = nn.Sequential(conv_block(4 * C, d, 5), conv_block(d, d, 5, dilation=2))
        self.patch_embed = nn.Conv1d(d, d, enc_patch, stride=enc_patch)
        self.enc_pos = nn.Parameter(torch.zeros(1, T // enc_patch, d))
        self.encoder = nn.ModuleList(_Block(d, n_heads, dropout, causal=False) for _ in range(enc_layers))
        self.enc_ln = nn.LayerNorm(d)
        # decoder: vocabulary BOS | K types | C+1 sensors; patch inputs are continuous
        self.type_off, self.sensor_off = 1, 1 + K
        self.vocab = 1 + K + C + 1
        self.tok = nn.Embedding(self.vocab, d)
        self.patch_in = nn.Linear(3 * self.P, d)       # previous written patch, measured patch, its diff
        self.dec_pos = nn.Parameter(torch.zeros(1, 3 + self.NP, d))
        self.decoder = nn.ModuleList(_Block(d, n_heads, dropout, causal=True, cross=True)
                                     for _ in range(dec_layers))
        self.dec_ln = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, self.vocab, bias=False)
        self.lm_head.weight = self.tok.weight
        self.patch_out = nn.Linear(d, 3 * self.P)       # mean, log-sigma, copy-gate logit
        nn.init.normal_(self.tok.weight, std=0.02)
        for p in (self.enc_pos, self.dec_pos):
            nn.init.trunc_normal_(p, std=0.02)

    def encode(self, x):
        h = self.stem(self.det_features(x).transpose(1, 2))
        h = self.patch_embed(h).transpose(1, 2) + self.enc_pos
        for blk in self.encoder:
            h = blk(h)
        return self.enc_ln(h)

    def _decode(self, seq, mem):
        h = seq + self.dec_pos[:, :seq.shape[1]]
        for blk in self.decoder:
            h = blk(h, mem)
        return self.dec_ln(h)

    def _bos(self, B):
        return self.tok(torch.zeros(B, 1, dtype=torch.long, device=self.dec_pos.device))

    def _patch_tokens(self, prev_col, meas_col):
        """(B, T) previous written column (shifted by one patch inside) and measured column
        -> (B, NP, d) decoder inputs."""
        B, T = meas_col.shape
        prev = torch.cat([torch.zeros_like(prev_col[:, :self.P]), prev_col[:, :-self.P]], dim=1)
        dm = torch.diff(meas_col, dim=1, prepend=meas_col[:, :1])
        f = torch.stack([prev, meas_col, dm], dim=1).view(B, 3, self.NP, self.P)
        return self.patch_in(f.permute(0, 2, 1, 3).reshape(B, self.NP, 3 * self.P))

    def _patch_out(self, h, meas_col):
        B = h.shape[0]
        o = self.patch_out(h).view(B, -1, 3, self.P)
        mu = o[:, :, 0].reshape(B, -1)
        logs = o[:, :, 1].reshape(B, -1).clamp(LOGS_MIN, LOGS_MAX)
        gate = torch.sigmoid(o[:, :, 2].reshape(B, -1))
        n = mu.shape[1]
        return mu, logs, gate, gate * mu + (1 - gate) * meas_col[:, :n]

    def forward_tf(self, x, y_type, y_sensor, clean_col):
        """Teacher-forced pass. Returns type logits, sensor logits, (mu, logs, gate, repaired)."""
        B = x.shape[0]
        mem = self.encode(x)
        s = (y_sensor - 1).clamp(min=0)
        meas = self.column_units(x, s)
        seq = torch.cat([self._bos(B), self.tok(self.type_off + y_type)[:, None],
                         self.tok(self.sensor_off + y_sensor)[:, None],
                         self._patch_tokens(clean_col, meas)], dim=1)
        h = self._decode(seq, mem)
        logits = self.lm_head(h[:, :2])
        return (logits[:, 0, self.type_off:self.sensor_off],
                logits[:, 1, self.sensor_off:], self._patch_out(h[:, 3:], meas))

    def forward(self, x):
        lt, ls = self.decode(x, return_scores=True)
        return lt, ls

    @torch.no_grad()
    def decode(self, x, return_scores=False, mem=None):
        """Write TYPE SENSOR, decoded jointly and exactly over all K x (C+1) pairs."""
        B = x.shape[0]
        mem = self.encode(x) if mem is None else mem
        types = torch.arange(self.K, device=x.device).repeat(B)
        seq = torch.cat([self._bos(B * self.K), self.tok(self.type_off + types)[:, None]], dim=1)
        h = self._decode(seq, mem.repeat_interleave(self.K, dim=0))
        logits = self.lm_head(h)
        lp_type = logits[:, 0, self.type_off:self.sensor_off].view(B, self.K, -1)[:, 0].log_softmax(-1)
        lp_sens = logits[:, 1, self.sensor_off:].log_softmax(-1).view(B, self.K, -1)
        joint = lp_type[:, :, None] + lp_sens
        if return_scores:
            return joint.logsumexp(2), joint.logsumexp(1)
        flat = joint.view(B, -1).argmax(1)
        return flat // joint.shape[2], flat % joint.shape[2]

    @torch.no_grad()
    def generate_repair(self, x, fault_type, sensor, sample=False, temperature=1.0, mem=None):
        """Write the faulty sensor's clean readings patch by patch.

        Returns (repaired raw column (B, T), sigma in raw units (B, T), copy gate (B, T)).
        """
        B, T, _ = x.shape
        mem = self.encode(x) if mem is None else mem
        meas = self.column_units(x, sensor)
        out = torch.zeros_like(meas)
        sig, gates = torch.zeros_like(meas), torch.zeros_like(meas)
        head = torch.cat([self._bos(B), self.tok(self.type_off + fault_type)[:, None],
                          self.tok(self.sensor_off + sensor + 1)[:, None]], dim=1)
        for k in range(self.NP):
            toks = self._patch_tokens(out, meas)[:, :k + 1]
            h = self._decode(torch.cat([head, toks], dim=1), mem)[:, -1:]
            mu, logs, gate, _ = self._patch_out(h, meas[:, k * self.P:(k + 1) * self.P])
            val = mu + temperature * logs.exp() * torch.randn_like(mu) if sample else mu
            sl = slice(k * self.P, (k + 1) * self.P)
            out[:, sl] = gate * val + (1 - gate) * meas[:, sl]
            sig[:, sl], gates[:, sl] = gate * logs.exp(), gate
        return (self.column_to_raw(out, x, sensor), sig * self.rscale[sensor][:, None], gates)

    def loss(self, x, y_type, y_sensor, onset, clean_col, **_):
        lt, ls, (mu, logs, gate, rep) = self.forward_tf(x, y_type, y_sensor, clean_col)
        det = F.cross_entropy(lt, y_type) + F.cross_entropy(ls, y_sensor)
        out = {"det": det}
        f = y_sensor > 0
        if f.any():
            tgt = clean_col[f]
            out["rep"] = (((rep[f] - tgt) ** 2).mean() + 0.1 * ((mu[f] - tgt) ** 2).mean()
                          + 0.05 * _gauss_nll(mu[f], logs[f], tgt).mean())
        out["total"] = det + out.get("rep", 0.0)
        return out


GEN_ARCHS = {"gpt": FaultGPT, "t5": FaultT5}
PRETRAINED_ARCHS = ("gpt2", "chronos")       # iot_fault/pretrained_gen.py, imported on demand


def build_generative(arch, n_sensors, n_fault_types, **config):
    if arch in PRETRAINED_ARCHS:
        from .pretrained_gen import ChronosT5Fault, GPT2Fault
        cls = {"gpt2": GPT2Fault, "chronos": ChronosT5Fault}[arch]
        return cls(n_sensors, n_fault_types, **config)
    return GEN_ARCHS[arch](n_sensors, n_fault_types, **config)


def load_generative(path):
    ckpt = torch.load(path, map_location="cpu")
    model = build_generative(ckpt["arch"], len(ckpt["sensors"]), len(ckpt["fault_types"]),
                             **ckpt.get("config", {}))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


# --------------------------------------------------------------------------- batch helpers
@torch.no_grad()
def detect_batch(model, X, batch_size=500):
    """Run a generative model's detection on raw windows. Returns numpy type, sensor, onset
    (onset is None for FaultT5, which doesn't write one)."""
    model.eval()
    pts, pss, pos = [], [], []
    for s in range(0, len(X), batch_size):
        x = torch.from_numpy(X[s:s + batch_size])
        if isinstance(model, FaultGPT):
            pt, ps, po = model.decode(x)
            pos.append(po.numpy())
        else:
            pt, ps = model.decode(x)
        pts.append(pt.numpy())
        pss.append(ps.numpy())
    return np.concatenate(pts), np.concatenate(pss), (np.concatenate(pos) if pos else None)


@torch.no_grad()
def repair_batch_gen(model, X, type_idx, sensor_idx, onset=None, batch_size=500, sample=False,
                     early=4):
    """Same contract as repair.repair_batch: windows called healthy pass through unchanged.

    onset : (N,) first bad step, needed by FaultGPT (its own detection writes one). The
            repair starts `early` steps before it, the way the model was trained.
    """
    model.eval()
    out = X.copy()
    todo = np.where((type_idx != 0) & (sensor_idx != 0))[0]
    T = X.shape[1]
    for s in range(0, len(todo), batch_size):
        i = todo[s:s + batch_size]
        x = torch.from_numpy(X[i])
        ft = torch.from_numpy(type_idx[i]).long()
        sens = torch.from_numpy(sensor_idx[i] - 1).long()
        if isinstance(model, FaultGPT):
            st = torch.from_numpy(np.clip(onset[i] - early, CLEAN_PREFIX, T - 1)).long()
            col, _ = model.generate_repair(x, ft, sens, st, sample=sample)
        else:
            col, _, _ = model.generate_repair(x, ft, sens, sample=sample)
        out[i, :, sensor_idx[i] - 1] = col.numpy()
    return out
