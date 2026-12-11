"""RepairNet: a learned alternative to the rule-based repair in repair.py.

Given a faulty window, which sensor is faulty and what kind of fault it is
(from the detector), RepairNet rebuilds the clean signal for that sensor.

    input  : window (B, T, C), fault type (B,), faulty sensor (B,) 0-based
    output : repaired column (B, T) for that sensor

Two outputs per time step:
    value : what the healthy sensor should read
    gate  : 0..1, how much to trust `value` over the measured reading
The repaired column is gate * value + (1 - gate) * measured. The gate lets the
network keep good readings exactly (the healthy prefix, the samples between
spikes) and only overwrite the ones it believes are bad.

Scaling: each sensor is shifted by the mean of its first CLEAN_PREFIX samples
(faults never start before T//8, so these are always healthy, and a dropout's
zeros can't skew them) and divided by that sensor's typical within-window
spread, learned from the training data. In those units the loss is close to
the NRMSE that repair_eval.py reports.
"""
import numpy as np
import torch
import torch.nn as nn

from .model import conv_block

CLEAN_PREFIX = 16      # data.py: onset >= T // 8 = 16
CLIP = 50.0            # clamp on scaled inputs


class RepairNet(nn.Module):
    def __init__(self, n_sensors, n_fault_types, d_model=64, n_heads=4, n_layers=3,
                 max_len=128, dropout=0.1):
        super().__init__()
        self.n_sensors = n_sensors
        self.register_buffer("scale", torch.ones(n_sensors))
        # per step: C scaled values + C first differences + C one-hot "this is the faulty sensor"
        c_in = 3 * n_sensors
        self.type_emb = nn.Embedding(n_fault_types, d_model)
        self.stem = nn.Sequential(conv_block(c_in, d_model, 5), conv_block(d_model, d_model, 5))
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 2)        # value, gate logit

    def set_scale(self, scale):
        self.scale.copy_(torch.as_tensor(scale, dtype=torch.float32))

    def _offset(self, x):
        return x[:, :CLEAN_PREFIX].mean(dim=1, keepdim=True)            # (B, 1, C)

    def forward(self, x, fault_type, sensor):
        """Returns (repaired, value, gate) in scaled units for the faulty sensor, each (B, T)."""
        B, T, C = x.shape
        # Clamp so a dropout (pressure reading 0 instead of ~1000, thousands of scaled
        # units away) can't dominate. Real faults in this data stay well inside +-CLIP.
        z = ((x - self._offset(x)) / self.scale).clamp(-CLIP, CLIP)       # (B, T, C)
        dz = torch.diff(z, dim=1, prepend=z[:, :1])
        onehot = nn.functional.one_hot(sensor, C).float()[:, None].expand(B, T, C)
        h = self.stem(torch.cat([z, dz, onehot], dim=2).transpose(1, 2)).transpose(1, 2)
        h = h + self.pos[:, :T] + self.type_emb(fault_type)[:, None]
        h = self.norm(self.encoder(h))
        o = self.out(h)
        value, gate = o[..., 0], torch.sigmoid(o[..., 1])
        measured = z.gather(2, sensor[:, None, None].expand(B, T, 1))[..., 0]
        repaired = gate * value + (1 - gate) * measured
        return repaired, value, gate

    @torch.no_grad()
    def repair(self, x, fault_type, sensor):
        """Repaired column in raw units, (B, T)."""
        repaired, _, _ = self(x, fault_type, sensor)
        idx = sensor[:, None, None]
        offset = self._offset(x).gather(2, idx)[:, :, 0]                  # (B, 1)
        return repaired * self.scale[sensor][:, None] + offset


def fit_scale(X_clean):
    """Typical within-window std of each sensor on clean data, (C,)."""
    return np.median(X_clean.std(axis=1), axis=0).astype(np.float32) + 1e-3


def load_repair_net(path):
    ckpt = torch.load(path, map_location="cpu")
    net = RepairNet(len(ckpt["sensors"]), len(ckpt["fault_types"]), **ckpt.get("config", {}))
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net


def repair_batch_nn(net, X, type_idx, sensor_idx, batch_size=512):
    """Same contract as repair.repair_batch, using RepairNet.

    type_idx   : (N,) index into FAULT_TYPES
    sensor_idx : (N,) 0 = no fault, 1..C = faulty sensor (detector's sensor head)
    Windows the detector calls healthy are returned unchanged.
    """
    out = X.copy()
    todo = np.where((type_idx != 0) & (sensor_idx != 0))[0]
    for s in range(0, len(todo), batch_size):
        i = todo[s:s + batch_size]
        sens = torch.from_numpy(sensor_idx[i] - 1).long()
        col = net.repair(torch.from_numpy(X[i]), torch.from_numpy(type_idx[i]).long(), sens).numpy()
        out[i, :, sensor_idx[i] - 1] = col
    return out
