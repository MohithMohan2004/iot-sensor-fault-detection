"""Pretrained generative transformers, fine-tuned to detect a sensor fault and write the repair.

FaultGPT and FaultT5 in generative.py are trained from scratch. The two models here start
from public pretrained weights and are fine-tuned on the same data and the same task:

    GPT2Fault     decoder-only. OpenAI GPT-2 (124M, pretrained on web text), first 6 of its
                  12 layers, adapted to time series the way "One Fits All" / GPT4TS does it
                  (Zhou et al., NeurIPS 2023): new input and output layers around the
                  pretrained transformer. One causal sequence:
                      <DET> w_0 .. w_15 <SEP>  TYPE SENSOR  p_0 .. p_15
                  w_i = a patch of 8 steps of the window (all sensors); the model writes the
                  fault type, the faulty sensor, then 16 patches of 8 clean readings of that
                  sensor. Each repair patch can see the whole window (it is in the prompt).

    ChronosT5Fault  encoder-decoder. Amazon Chronos-T5-small (46M), a T5 pretrained to
                  *generate* time series autoregressively (Ansari et al., 2024). The pretrained
                  encoder reads the window as 16 patch tokens (8 steps each); the pretrained decoder writes
                      <BOS> TYPE SENSOR  p_0 .. p_15
                  exactly like FaultT5.

Both keep FaultT5's repair scheme: each written patch is a Gaussian (mean, log-sigma) per
reading plus a copy gate that mixes the written value with the measured one, so healthy
readings pass through. Their interface is FaultT5's (decode -> type, sensor;
generate_repair -> column, sigma, gate), so detect_batch / repair_batch_gen / benchmark.py
handle them unchanged.

The pretrained layers are fine-tuned at a tenth of the learning rate of the new layers
(param_groups). Outputs go through a fresh LayerNorm and new, untied heads: GPT-2's final
hidden state has a few dimensions of size 10-25, and an LM head tied to small new
embeddings turned those into logits of +-20 (a first GPT-2 run reached only 48 % after an
epoch). New input embeddings are layer-normed and scaled to the size of the
pretrained model's own embeddings, so the pretrained layers see inputs of a familiar size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .generative import LOGS_MIN, LOGS_MAX, _GenBase, _gauss_nll
from .model import conv_block


class _PatchIO(nn.Module):
    """Window -> patch tokens (encoder side), repair patches in / out (decoder side)."""

    def __init__(self, C, d, T, enc_patch=4, dec_patch=8, stem=128):
        super().__init__()
        self.P, self.NP = dec_patch, T // dec_patch
        self.stem = nn.Sequential(conv_block(4 * C, stem, 5), conv_block(stem, stem, 5, dilation=2))
        self.patch_embed = nn.Conv1d(stem, d, enc_patch, stride=enc_patch)
        self.win_ln = nn.LayerNorm(d)
        self.patch_in = nn.Linear(3 * dec_patch, d)      # previous written patch, measured patch, its diff
        self.in_ln = nn.LayerNorm(d)
        self.patch_out = nn.Linear(d, 3 * dec_patch)     # mean, log-sigma, copy-gate logit

    def window_tokens(self, feats, scale):
        h = self.patch_embed(self.stem(feats.transpose(1, 2))).transpose(1, 2)
        return self.win_ln(h) * scale

    def patch_tokens(self, prev_col, meas_col, scale):
        """(B, T) written column (shifted one patch inside) + measured column -> (B, NP, d)."""
        B, T = meas_col.shape
        prev = torch.cat([torch.zeros_like(prev_col[:, :self.P]), prev_col[:, :-self.P]], dim=1)
        dm = torch.diff(meas_col, dim=1, prepend=meas_col[:, :1])
        f = torch.stack([prev, meas_col, dm], dim=1).view(B, 3, self.NP, self.P)
        return self.in_ln(self.patch_in(f.permute(0, 2, 1, 3).reshape(B, self.NP, 3 * self.P))) * scale

    def out(self, h, meas_col):
        B = h.shape[0]
        o = self.patch_out(h).view(B, -1, 3, self.P)
        mu = o[:, :, 0].reshape(B, -1)
        logs = o[:, :, 1].reshape(B, -1).clamp(LOGS_MIN, LOGS_MAX)
        gate = torch.sigmoid(o[:, :, 2].reshape(B, -1))
        n = mu.shape[1]
        return mu, logs, gate, gate * mu + (1 - gate) * meas_col[:, :n]


def _repair_loss(mu, logs, rep, tgt):
    return ((rep - tgt) ** 2).mean() + 0.1 * ((mu - tgt) ** 2).mean() + 0.05 * _gauss_nll(mu, logs, tgt).mean()


def _noisy_history(clean_col, f, tf_noise):
    """Teacher-forcing history with a little noise on faulty windows, so the model doesn't
    trust its own previous patch blindly (exposure bias, see FaultGPT.loss)."""
    if not tf_noise:
        return clean_col
    amp = torch.rand(clean_col.shape[0], 1, device=clean_col.device) * f[:, None].float()
    return clean_col + tf_noise * amp * torch.randn_like(clean_col)


class _PretrainedBase(_GenBase):
    pretrained_prefix = ()           # attribute names of the pretrained modules

    def _make_heads(self, d):
        self.out_ln = nn.LayerNorm(d)
        self.type_head = nn.Linear(d, self.K)
        self.sensor_head = nn.Linear(d, self.C + 1)

    def _type_logits(self, h):
        return self.type_head(self.out_ln(h))

    def _sensor_logits(self, h):
        return self.sensor_head(self.out_ln(h))

    def _patch(self, h, meas):
        return self.io.out(self.out_ln(h), meas)

    def param_groups(self, lr, backbone_mult=0.1):
        pre = [p for n, p in self.named_parameters() if n.split(".")[0] in self.pretrained_prefix]
        ids = {id(p) for p in pre}
        new = [p for p in self.parameters() if id(p) not in ids]
        return [{"params": pre, "lr": lr * backbone_mult}, {"params": new, "lr": lr}]

    def forward(self, x):
        return self.decode(x, return_scores=True)


# --------------------------------------------------------------------------- GPT-2
class GPT2Fault(_PretrainedBase):
    """Pretrained GPT-2 (decoder-only), fine-tuned to write TYPE SENSOR and the repair."""

    DET, SEP = 0, 1
    pretrained_prefix = ("gpt",)

    def __init__(self, n_sensors, n_fault_types, base="gpt2", n_layers=6, max_len=128,
                 enc_patch=8, pretrained=True):
        super().__init__(n_sensors, n_fault_types, max_len)
        from transformers import GPT2Config, GPT2Model
        C, K = n_sensors, n_fault_types
        if pretrained:
            gpt = GPT2Model.from_pretrained(base)
        else:
            gpt = GPT2Model(GPT2Config.from_pretrained(base))
        gpt.h = gpt.h[:n_layers]
        gpt.config.n_layer = n_layers
        ref = float(gpt.wte.weight.detach().std())
        gpt.wte = nn.Embedding(1, gpt.config.n_embd)      # unused: inputs come as embeddings
        self.gpt = gpt
        self.config_ckpt = {"base": base, "n_layers": n_layers, "enc_patch": enc_patch, "pretrained": False}
        d = gpt.config.n_embd
        self.register_buffer("ref_std", torch.tensor(ref))
        self.io = _PatchIO(C, d, max_len, enc_patch)
        # vocabulary: DET SEP | K types | C+1 sensors
        self.type_off, self.sensor_off = 2, 2 + K
        self.vocab = 2 + K + C + 1
        self.tok = nn.Embedding(self.vocab, d)
        nn.init.normal_(self.tok.weight, std=ref)
        self._make_heads(d)
        self.n_pre = 1 + self.T // enc_patch + 1           # <DET> window patches <SEP>

    def _tok(self, idx):
        return self.tok(idx)

    def _special(self, i, B):
        return self.tok(torch.full((B, 1), i, dtype=torch.long, device=self.ref_std.device))

    def _prefix(self, x):
        B = x.shape[0]
        w = self.io.window_tokens(self.det_features(x), self.ref_std)
        return torch.cat([self._special(self.DET, B), w, self._special(self.SEP, B)], dim=1)

    def _run(self, emb, cache=None):
        o = self.gpt(inputs_embeds=emb, past_key_values=cache, use_cache=cache is not None)
        return o.last_hidden_state, o.past_key_values

    def forward_tf(self, x, y_type, y_sensor, prev_col):
        s = (y_sensor - 1).clamp(min=0)
        meas = self.column_units(x, s)
        seq = torch.cat([self._prefix(x), self.tok(self.type_off + y_type)[:, None],
                         self.tok(self.sensor_off + y_sensor)[:, None],
                         self.io.patch_tokens(prev_col, meas, self.ref_std)], dim=1)
        h, _ = self._run(seq)
        L = self.n_pre
        lt = self._type_logits(h[:, L - 1])
        ls = self._sensor_logits(h[:, L])
        return lt, ls, self._patch(h[:, L + 2:], meas)

    def loss(self, x, y_type, y_sensor, onset, clean_col, tf_noise=0.1, **_):
        f = y_sensor > 0
        lt, ls, (mu, logs, gate, rep) = self.forward_tf(x, y_type, y_sensor,
                                                        _noisy_history(clean_col, f, tf_noise))
        out = {"det": F.cross_entropy(lt, y_type) + F.cross_entropy(ls, y_sensor)}
        if f.any():
            out["rep"] = _repair_loss(mu[f], logs[f], rep[f], clean_col[f])
        out["total"] = out["det"] + out.get("rep", 0.0)
        return out

    @torch.no_grad()
    def decode(self, x, return_scores=False):
        """TYPE SENSOR, decoded exactly over all K x (C+1) pairs: the prompt runs once, its KV
        cache is copied K ways and each copy gets one TYPE token."""
        from transformers import DynamicCache
        B = x.shape[0]
        h, cache = self._run(self._prefix(x), DynamicCache())
        lp_type = self._type_logits(h[:, -1]).log_softmax(-1)
        cache.batch_repeat_interleave(self.K)
        types = torch.arange(self.K, device=x.device).repeat(B)
        h, _ = self._run(self.tok(self.type_off + types)[:, None], cache)
        lp_sens = self._sensor_logits(h[:, -1]).log_softmax(-1).view(B, self.K, -1)
        joint = lp_type[:, :, None] + lp_sens
        if return_scores:
            return joint.logsumexp(2), joint.logsumexp(1)
        flat = joint.view(B, -1).argmax(1)
        return flat // joint.shape[2], flat % joint.shape[2]

    @torch.no_grad()
    def generate_repair(self, x, fault_type, sensor, sample=False, temperature=1.0):
        """Write the faulty sensor patch by patch (KV-cached). Returns raw column, sigma, gate."""
        from transformers import DynamicCache
        B, T, _ = x.shape
        P = self.io.P
        meas = self.column_units(x, sensor)
        out, sig, gates = torch.zeros_like(meas), torch.zeros_like(meas), torch.zeros_like(meas)
        head = torch.cat([self._prefix(x), self.tok(self.type_off + fault_type)[:, None],
                          self.tok(self.sensor_off + sensor + 1)[:, None]], dim=1)
        _, cache = self._run(head, DynamicCache())
        for k in range(self.io.NP):
            tok = self.io.patch_tokens(out, meas, self.ref_std)[:, k:k + 1]
            h, cache = self._run(tok, cache)
            sl = slice(k * P, (k + 1) * P)
            mu, logs, gate, _ = self._patch(h, meas[:, sl])
            val = mu + temperature * logs.exp() * torch.randn_like(mu) if sample else mu
            out[:, sl] = gate * val + (1 - gate) * meas[:, sl]
            sig[:, sl], gates[:, sl] = gate * logs.exp(), gate
        return self.column_to_raw(out, x, sensor), sig * self.rscale[sensor][:, None], gates


# --------------------------------------------------------------------------- Chronos-T5
class ChronosT5Fault(_PretrainedBase):
    """Pretrained Chronos-T5 (encoder-decoder), fine-tuned to write TYPE SENSOR and the repair."""

    BOS = 0
    pretrained_prefix = ("encoder", "decoder")

    def __init__(self, n_sensors, n_fault_types, base="amazon/chronos-t5-small", max_len=128,
                 enc_patch=8, pretrained=True):
        super().__init__(n_sensors, n_fault_types, max_len)
        from transformers import AutoConfig, T5ForConditionalGeneration
        C, K = n_sensors, n_fault_types
        if pretrained:
            t5 = T5ForConditionalGeneration.from_pretrained(base)
        else:
            t5 = T5ForConditionalGeneration(AutoConfig.from_pretrained(base))
        ref = float(t5.shared.weight.detach().std())
        d = t5.config.d_model
        self.encoder, self.decoder = t5.encoder, t5.decoder
        self.config_ckpt = {"base": base, "enc_patch": enc_patch, "pretrained": False}
        self.register_buffer("ref_std", torch.tensor(ref))
        self.io = _PatchIO(C, d, max_len, enc_patch)
        self.type_off, self.sensor_off = 1, 1 + K
        self.vocab = 1 + K + C + 1
        self.tok = nn.Embedding(self.vocab, d)
        nn.init.normal_(self.tok.weight, std=ref)
        self._make_heads(d)

    def encode(self, x):
        w = self.io.window_tokens(self.det_features(x), self.ref_std)
        return self.encoder(inputs_embeds=w).last_hidden_state

    def _decode(self, seq, mem):
        return self.decoder(inputs_embeds=seq, encoder_hidden_states=mem).last_hidden_state

    def _bos(self, B):
        return self.tok(torch.zeros(B, 1, dtype=torch.long, device=self.ref_std.device))

    def forward_tf(self, x, y_type, y_sensor, prev_col):
        B = x.shape[0]
        mem = self.encode(x)
        s = (y_sensor - 1).clamp(min=0)
        meas = self.column_units(x, s)
        seq = torch.cat([self._bos(B), self.tok(self.type_off + y_type)[:, None],
                         self.tok(self.sensor_off + y_sensor)[:, None],
                         self.io.patch_tokens(prev_col, meas, self.ref_std)], dim=1)
        h = self._decode(seq, mem)
        return (self._type_logits(h[:, 0]),
                self._sensor_logits(h[:, 1]), self._patch(h[:, 3:], meas))

    def loss(self, x, y_type, y_sensor, onset, clean_col, tf_noise=0.1, **_):
        f = y_sensor > 0
        lt, ls, (mu, logs, gate, rep) = self.forward_tf(x, y_type, y_sensor,
                                                        _noisy_history(clean_col, f, tf_noise))
        out = {"det": F.cross_entropy(lt, y_type) + F.cross_entropy(ls, y_sensor)}
        if f.any():
            out["rep"] = _repair_loss(mu[f], logs[f], rep[f], clean_col[f])
        out["total"] = out["det"] + out.get("rep", 0.0)
        return out

    @torch.no_grad()
    def decode(self, x, return_scores=False, mem=None):
        B = x.shape[0]
        mem = self.encode(x) if mem is None else mem
        types = torch.arange(self.K, device=x.device).repeat(B)
        seq = torch.cat([self._bos(B * self.K), self.tok(self.type_off + types)[:, None]], dim=1)
        h = self._decode(seq, mem.repeat_interleave(self.K, dim=0))
        lp_type = self._type_logits(h[:, 0]).view(B, self.K, -1)[:, 0].log_softmax(-1)
        lp_sens = self._sensor_logits(h[:, 1]).log_softmax(-1).view(B, self.K, -1)
        joint = lp_type[:, :, None] + lp_sens
        if return_scores:
            return joint.logsumexp(2), joint.logsumexp(1)
        flat = joint.view(B, -1).argmax(1)
        return flat // joint.shape[2], flat % joint.shape[2]

    @torch.no_grad()
    def generate_repair(self, x, fault_type, sensor, sample=False, temperature=1.0, mem=None):
        B, T, _ = x.shape
        P = self.io.P
        mem = self.encode(x) if mem is None else mem
        meas = self.column_units(x, sensor)
        out, sig, gates = torch.zeros_like(meas), torch.zeros_like(meas), torch.zeros_like(meas)
        head = torch.cat([self._bos(B), self.tok(self.type_off + fault_type)[:, None],
                          self.tok(self.sensor_off + sensor + 1)[:, None]], dim=1)
        for k in range(self.io.NP):
            toks = self.io.patch_tokens(out, meas, self.ref_std)[:, :k + 1]
            h = self._decode(torch.cat([head, toks], dim=1), mem)[:, -1:]
            sl = slice(k * P, (k + 1) * P)
            mu, logs, gate, _ = self._patch(h, meas[:, sl])
            val = mu + temperature * logs.exp() * torch.randn_like(mu) if sample else mu
            out[:, sl] = gate * val + (1 - gate) * meas[:, sl]
            sig[:, sl], gates[:, sl] = gate * logs.exp(), gate
        return self.column_to_raw(out, x, sensor), sig * self.rscale[sensor][:, None], gates
