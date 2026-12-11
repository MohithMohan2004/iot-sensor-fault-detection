"""1D-CNN that classifies the fault type and localises the faulty sensor."""
import torch
import torch.nn as nn


def conv_block(c_in, c_out, k, dilation=1):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, padding=dilation * (k // 2), dilation=dilation),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    )


class FaultNet(nn.Module):
    def __init__(self, n_sensors, n_fault_types, hidden=64, dropout=0.3):
        super().__init__()
        # Input channels: raw signal + first difference for each sensor.
        # The difference makes stuck / spike faults much easier to see.
        c_in = 2 * n_sensors
        self.features = nn.Sequential(
            conv_block(c_in, hidden, 7),
            conv_block(hidden, hidden, 5, dilation=2),
            conv_block(hidden, hidden, 5, dilation=4),
            conv_block(hidden, hidden, 3, dilation=8),
        )
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.type_head = nn.Linear(hidden, n_fault_types)
        self.sensor_head = nn.Linear(hidden, n_sensors + 1)  # +1 for "no fault"

    def forward(self, x):
        # x: (B, T, C) -> (B, 2C, T)
        x = x.transpose(1, 2)
        # Per-window, per-sensor normalisation: each node has its own baseline
        # (e.g. pressure 1000-1025 hPa), so faults are only visible relative
        # to that window's own level and spread.
        x = (x - x.mean(dim=2, keepdim=True)) / (x.std(dim=2, keepdim=True) + 1e-3)
        dx = torch.diff(x, dim=2, prepend=x[:, :, :1])
        h = self.features(torch.cat([x, dx], dim=1))
        # global average + max pooling over time
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        h = self.head(h)
        return self.type_head(h), self.sensor_head(h)


class FaultTransformer(nn.Module):
    """Conv-stem + patch transformer encoder (PatchTST-style, encoder only).

    1. Same front end as FaultNet: per-window, per-sensor normalisation plus
       the first difference of each signal.
    2. A small conv stem at full time resolution picks up sharp, local events
       (spikes, sudden dropouts) before anything is downsampled.
    3. A strided conv cuts the window into patches; each patch is one token.
       128 steps / patch 8 = 16 tokens, so attention is cheap on a CPU.
    4. A learned positional embedding tells the encoder *where* each token is,
       which matters for drift and for when a fault starts.
    5. A pre-norm TransformerEncoder lets every patch attend to every other
       patch, so slow, window-wide changes (drift) are easy to compare.
    6. A CLS token plus mean/max pooling over patches feeds the same two heads
       as FaultNet, so the rest of the code doesn't need to change.
    """

    def __init__(self, n_sensors, n_fault_types, d_model=64, n_heads=4, n_layers=3,
                 patch=8, max_len=128, dropout=0.1, head_dropout=0.3):
        super().__init__()
        c_in = 2 * n_sensors
        self.patch = patch
        self.stem = conv_block(c_in, d_model, 5)
        self.patch_embed = nn.Conv1d(d_model, d_model, kernel_size=patch, stride=patch)
        n_tokens = (max_len + patch - 1) // patch
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens + 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(),
                                  nn.Dropout(head_dropout))
        self.type_head = nn.Linear(d_model, n_fault_types)
        self.sensor_head = nn.Linear(d_model, n_sensors + 1)  # +1 for "no fault"

    def forward(self, x):
        # x: (B, T, C) -> (B, C, T)
        x = x.transpose(1, 2)
        x = (x - x.mean(dim=2, keepdim=True)) / (x.std(dim=2, keepdim=True) + 1e-3)
        dx = torch.diff(x, dim=2, prepend=x[:, :, :1])
        h = self.stem(torch.cat([x, dx], dim=1))
        # pad so T is a multiple of the patch size
        pad = (-h.shape[2]) % self.patch
        if pad:
            h = nn.functional.pad(h, (0, pad), mode="replicate")
        tokens = self.patch_embed(h).transpose(1, 2)            # (B, N, d)
        if tokens.shape[1] + 1 > self.pos.shape[1]:
            raise ValueError(f"window too long: {tokens.shape[1]} patches, "
                             f"max {self.pos.shape[1] - 1}")
        cls = self.cls.expand(tokens.shape[0], -1, -1)
        z = torch.cat([cls, tokens], dim=1) + self.pos[:, :tokens.shape[1] + 1]
        z = self.norm(self.encoder(z))
        patches = z[:, 1:]
        h = torch.cat([z[:, 0], patches.mean(dim=1), patches.amax(dim=1)], dim=1)
        h = self.head(h)
        return self.type_head(h), self.sensor_head(h)


class _DropPath(nn.Module):
    """Stochastic depth: randomly skip a residual branch for whole samples.

    Used instead of element-wise dropout inside the blocks. It regularizes
    just as well and needs one random number per sample, not one per
    activation, which matters a lot on a CPU.
    """

    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand(x.shape[0], *([1] * (x.dim() - 1)), device=x.device) >= self.p
        return x * keep / (1 - self.p)


class _AxialBlock(nn.Module):
    """One pre-norm block: attention along time, then across sensors, then an MLP."""

    def __init__(self, d, n_heads, drop_path):
        super().__init__()
        self.norm_t = nn.LayerNorm(d)
        self.attn_t = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.norm_s = nn.LayerNorm(d)
        self.attn_s = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.norm_f = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.drop = _DropPath(drop_path)

    def forward(self, z):
        B, C, N, d = z.shape
        # time attention: each sensor's tokens attend to that sensor's other tokens
        h = self.norm_t(z).reshape(B * C, N, d)
        z = z + self.drop(self.attn_t(h, h, h, need_weights=False)[0].reshape(B, C, N, d))
        # sensor attention: at each time step, the sensors compare notes
        h = self.norm_s(z).transpose(1, 2).reshape(B * N, C, d)
        h = self.attn_s(h, h, h, need_weights=False)[0].reshape(B, N, C, d).transpose(1, 2)
        z = z + self.drop(h)
        return z + self.drop(self.ff(self.norm_f(z)))


class SensorTransformer(nn.Module):
    """Axial transformer with one token per (sensor, patch).

    FaultTransformer mixes all sensors into each token, so "which sensor?" has
    to be untangled again at the end. Here each sensor keeps its own token
    stream:

    1. Per sensor, three input features: the per-window z-score (shape), its
       first difference (stuck / spike / noise), and the level from the
       dataset-wide normalizer. Per-window z-scoring alone hides absolute
       level, which is what separates "reads 0" (dropout) from "frozen"
       (stuck).
    2. A conv stem shared by all sensors, then a strided conv into patches of
       8 steps: 4 sensors x 16 patches = 64 tokens. A learned sensor
       embedding tells the shared weights which sensor they're looking at.
    3. Each block attends along time within a sensor (onset, drift slope),
       then across sensors at the same time step (temperature and humidity
       should move together; the one that breaks the pattern is faulty).
    4. Each sensor gets its own CLS token. The sensor head scores each sensor
       from its own summary, plus a "none" score from the whole window. The
       fault-type head reads the sensor summaries weighted by how likely each
       sensor is to be the faulty one.
    """

    def __init__(self, n_sensors, n_fault_types, d_model=64, n_heads=4, n_layers=4,
                 patch=8, max_len=128, drop_path=0.1, head_dropout=0.2):
        super().__init__()
        n_feat = 3
        self.patch = patch
        stem_ch = 32
        self.stem = conv_block(n_feat, stem_ch, 5)
        self.patch_embed = nn.Conv1d(stem_ch, d_model, kernel_size=patch, stride=patch)
        n_tokens = (max_len + patch - 1) // patch
        self.cls = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, 1, n_tokens + 1, d_model))
        self.sensor_emb = nn.Parameter(torch.zeros(1, n_sensors, 1, d_model))
        for p in (self.cls, self.pos, self.sensor_emb):
            nn.init.trunc_normal_(p, std=0.02)
        # deeper blocks are skipped more often (standard stochastic-depth schedule)
        self.blocks = nn.ModuleList(
            _AxialBlock(d_model, n_heads, drop_path * (i + 1) / n_layers) for i in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.sensor_mlp = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(),
                                        nn.Dropout(head_dropout))
        self.sensor_score = nn.Linear(d_model, 1)
        self.none_score = nn.Linear(2 * d_model, 1)
        self.type_head = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(),
                                       nn.Dropout(head_dropout), nn.Linear(d_model, n_fault_types))

    def forward(self, x):
        # x: (B, T, C), already scaled by the dataset-wide Normalizer
        B, T, C = x.shape
        x = x.transpose(1, 2)                                    # (B, C, T)
        z = (x - x.mean(dim=2, keepdim=True)) / (x.std(dim=2, keepdim=True) + 1e-3)
        dz = torch.diff(z, dim=2, prepend=z[:, :, :1])
        level = x.clamp(-10, 10)
        f = torch.stack([z, dz, level], dim=2).reshape(B * C, 3, T)
        h = self.stem(f)
        pad = (-T) % self.patch
        if pad:
            h = nn.functional.pad(h, (0, pad), mode="replicate")
        tok = self.patch_embed(h).transpose(1, 2)                # (B*C, N, d)
        N, d = tok.shape[1], tok.shape[2]
        if N + 1 > self.pos.shape[2]:
            raise ValueError(f"window too long: {N} patches, max {self.pos.shape[2] - 1}")
        tok = tok.reshape(B, C, N, d)
        cls = self.cls.expand(B, C, 1, d)
        z = torch.cat([cls, tok], dim=2) + self.pos[:, :, :N + 1] + self.sensor_emb
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z)

        patches = z[:, :, 1:]
        per_sensor = torch.cat([z[:, :, 0], patches.mean(dim=2), patches.amax(dim=2)], dim=-1)
        hs = self.sensor_mlp(per_sensor)                         # (B, C, d)
        pooled = torch.cat([hs.mean(dim=1), hs.amax(dim=1)], dim=-1)
        sensor_logits = torch.cat([self.none_score(pooled), self.sensor_score(hs).squeeze(-1)], dim=1)
        # attend to the sensor(s) the sensor head thinks are faulty
        w = sensor_logits[:, 1:].softmax(dim=1).unsqueeze(-1)
        focus = (w * hs).sum(dim=1)
        type_logits = self.type_head(torch.cat([focus, pooled], dim=-1))
        return type_logits, sensor_logits


from iot_fault.popular import BertClassifier, ITransformer, VanillaTransformer  # noqa: E402

ARCHS = {"cnn": FaultNet, "transformer": FaultTransformer, "sensor_transformer": SensorTransformer,
         "vanilla": VanillaTransformer, "bert": BertClassifier, "itransformer": ITransformer}


def build_model(arch, n_sensors, n_fault_types, **config):
    """config: constructor settings (size, dropout, ...) chosen by tune_realistic.py"""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}, choose from {list(ARCHS)}")
    return ARCHS[arch](n_sensors, n_fault_types, **config)
