"""Well-known transformer architectures, adapted to fault classification.

All three get the same input features as SensorTransformer (per-window
z-score, its first difference, and the dataset-normalized level, for every
sensor) and return the same (type_logits, sensor_logits) pair, so train.py,
evaluate.py and repair_eval.py work with them unchanged.

    VanillaTransformer  Vaswani et al. 2017: one token per time step,
                        sinusoidal positions, post-norm encoder, mean pooling.
    BertClassifier      Devlin et al. 2019, BERT-Tiny config (L=2, H=128, A=2):
                        [CLS] token, learned positions, embedding LayerNorm,
                        post-norm GELU encoder, tanh pooler on [CLS].
                        Patches of 8 time steps play the role of word pieces.
    ITransformer        Liu et al. 2024 (iTransformer): the series of each
                        sensor is embedded as a single token, so attention
                        runs across sensors instead of across time.
"""
import math

import torch
import torch.nn as nn


def window_features(x):
    """(B, T, C) normalized readings -> (B, C, 3, T) per-sensor features."""
    x = x.transpose(1, 2)                                        # (B, C, T)
    z = (x - x.mean(dim=2, keepdim=True)) / (x.std(dim=2, keepdim=True) + 1e-3)
    dz = torch.diff(z, dim=2, prepend=z[:, :, :1])
    return torch.stack([z, dz, x.clamp(-10, 10)], dim=2)


def _encoder(d, n_heads, n_layers, ff, dropout, activation):
    # norm_first=False is the original post-norm layout used by both papers
    layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=ff, dropout=dropout,
                                       activation=activation, batch_first=True,
                                       norm_first=False)
    return nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)


class VanillaTransformer(nn.Module):
    def __init__(self, n_sensors, n_fault_types, d_model=64, n_heads=4, n_layers=3,
                 dropout=0.1, max_len=512):
        super().__init__()
        self.embed = nn.Linear(3 * n_sensors, d_model)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.scale = math.sqrt(d_model)
        self.drop = nn.Dropout(dropout)
        self.encoder = _encoder(d_model, n_heads, n_layers, 4 * d_model, dropout, "relu")
        self.type_head = nn.Linear(d_model, n_fault_types)
        self.sensor_head = nn.Linear(d_model, n_sensors + 1)

    def forward(self, x):
        B, T, C = x.shape
        f = window_features(x).reshape(B, 3 * C, T).transpose(1, 2)   # (B, T, 3C)
        h = self.drop(self.embed(f) * self.scale + self.pe[:, :T])
        h = self.encoder(h).mean(dim=1)
        return self.type_head(h), self.sensor_head(h)


class BertClassifier(nn.Module):
    def __init__(self, n_sensors, n_fault_types, hidden=128, n_heads=2, n_layers=2,
                 patch=8, max_len=128, dropout=0.1):
        super().__init__()
        self.patch = patch
        n_tokens = (max_len + patch - 1) // patch
        self.token_embed = nn.Linear(3 * n_sensors * patch, hidden)   # "word piece" embedding
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pos = nn.Embedding(n_tokens + 1, hidden)
        self.embed_norm = nn.LayerNorm(hidden, eps=1e-12)
        self.drop = nn.Dropout(dropout)
        self.encoder = _encoder(hidden, n_heads, n_layers, 4 * hidden, dropout, "gelu")
        self.pooler = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
        self.type_head = nn.Linear(hidden, n_fault_types)
        self.sensor_head = nn.Linear(hidden, n_sensors + 1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # BERT initialisation: N(0, 0.02) weights, zero biases
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        B, T, C = x.shape
        f = window_features(x).reshape(B, 3 * C, T)
        pad = (-T) % self.patch
        if pad:
            f = nn.functional.pad(f, (0, pad), mode="replicate")
        n = f.shape[2] // self.patch
        if n + 1 > self.pos.num_embeddings:
            raise ValueError(f"window too long: {n} patches, max {self.pos.num_embeddings - 1}")
        tok = f.reshape(B, 3 * C, n, self.patch).permute(0, 2, 1, 3).reshape(B, n, -1)
        h = torch.cat([self.cls.expand(B, -1, -1), self.token_embed(tok)], dim=1)
        h = self.drop(self.embed_norm(h + self.pos.weight[:n + 1]))
        h = self.pooler(self.encoder(h)[:, 0])
        h = self.drop(h)
        return self.type_head(h), self.sensor_head(h)


class ITransformer(nn.Module):
    def __init__(self, n_sensors, n_fault_types, d_model=128, n_heads=4, n_layers=3,
                 max_len=128, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        # the whole series of one sensor (3 features x T steps) -> one token
        self.embed = nn.Linear(3 * max_len, d_model)
        # The paper has no variate embedding (forecasting doesn't need one).
        # Here the heads must tell temperature from humidity, so add one.
        self.variate = nn.Parameter(torch.zeros(1, n_sensors, d_model))
        nn.init.trunc_normal_(self.variate, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.encoder = _encoder(d_model, n_heads, n_layers, 4 * d_model, dropout, "gelu")
        self.norm = nn.LayerNorm(d_model)
        self.sensor_score = nn.Linear(d_model, 1)                 # one score per sensor token
        self.none_score = nn.Linear(2 * d_model, 1)
        self.type_head = nn.Linear(2 * d_model, n_fault_types)

    def forward(self, x):
        B, T, C = x.shape
        if T != self.max_len:
            raise ValueError(f"iTransformer needs windows of exactly {self.max_len} steps, got {T}")
        h = self.embed(window_features(x).reshape(B, C, 3 * T)) + self.variate
        h = self.norm(self.encoder(self.drop(h)))                 # (B, C, d)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        sensor_logits = torch.cat([self.none_score(pooled), self.sensor_score(h).squeeze(-1)], dim=1)
        return self.type_head(pooled), sensor_logits
