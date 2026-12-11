"""Detect faults with FaultNet, repair them, and score the repair against the clean signal.

    python repair_eval.py                  # end to end: repair uses the network's predictions
    python repair_eval.py --oracle         # repair uses the true labels (upper bound)
    python repair_eval.py --repair nn      # use the learned RepairNet instead of the rules

Error is NRMSE on the faulty sensor: RMSE against the fault-free signal, divided by that
signal's own standard deviation. 0 = perfect, 1 = off by as much as the signal varies.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import load_model
from iot_fault.data import FAULT_TYPES, SENSORS, generate_dataset
from iot_fault.repair import repair_batch
from iot_fault.repair_net import load_repair_net, repair_batch_nn


def nrmse(x, clean, sensor_idx):
    """Per-window NRMSE on the (true) faulty sensor's column."""
    idx = np.arange(len(x))
    a, b = x[idx, :, sensor_idx], clean[idx, :, sensor_idx]
    return np.sqrt(((a - b) ** 2).mean(1)) / (b.std(1) + 1e-6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/faultnet.pt")
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="results")
    p.add_argument("--oracle", action="store_true", help="repair with the true labels")
    p.add_argument("--repair", choices=["rule", "nn"], default="rule",
                   help="rule-based repair (repair.py) or the learned RepairNet")
    p.add_argument("--repair-ckpt", default="checkpoints/repairnet.pt")
    args = p.parse_args()

    model, norm = load_model(args.ckpt)
    X, yt, ys, clean = generate_dataset(args.n_test, seed=args.seed, return_clean=True)
    if args.oracle:
        pt, ps = yt, ys
    else:
        with torch.no_grad():
            lt, ls = model(torch.from_numpy(norm(X)))
        pt, ps = lt.argmax(1).numpy(), ls.argmax(1).numpy()

    if args.repair == "nn":
        fixed = repair_batch_nn(load_repair_net(args.repair_ckpt), X, pt, ps)
    else:
        fixed = repair_batch(X, pt, ps)

    faulty = yt != 0
    sens = np.maximum(ys - 1, 0)
    before, after = nrmse(X, clean, sens), nrmse(fixed, clean, sens)

    src = "true labels" if args.oracle else "FaultNet predictions"
    method = "RepairNet" if args.repair == "nn" else "rule-based repair"
    print(f"{method} driven by {src}; NRMSE on the faulty sensor (lower is better)\n")
    print(f"{'':<9}{'':>5}{'--- median ---':>20}{'--- mean ---':>20}{'':>10}")
    print(f"{'fault':<9}{'n':>5}{'before':>10}{'after':>10}{'before':>10}{'after':>10}{'improved':>10}")

    def row(label, m):
        print(f"{label:<9}{m.sum():>5}{np.median(before[m]):>10.3f}{np.median(after[m]):>10.3f}"
              f"{before[m].mean():>10.3f}{after[m].mean():>10.3f}{(after[m] < before[m]).mean():>10.0%}")

    for k in range(1, len(FAULT_TYPES)):
        row(FAULT_TYPES[k], yt == k)
    row("ALL", faulty)
    print("(mean 'before' is inflated by dropout: pressure reads 0 instead of ~1000)")

    print("\nBy sensor (faulty windows only):")
    for c, name in enumerate(SENSORS):
        m = faulty & (sens == c)
        print(f"  {name:<12} median before {np.median(before[m]):.3f}  after {np.median(after[m]):.3f}")

    healthy = ~faulty
    untouched = np.all(fixed[healthy] == X[healthy], axis=(1, 2)).mean()
    print(f"\nHealthy windows left untouched: {untouched:.1%}")

    # Plot a typical example of each fault (the window with the median repair error), not a cherry-pick
    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, k in zip(axes.flat, range(1, len(FAULT_TYPES))):
        ids = np.where(yt == k)[0]
        i = ids[np.argsort(after[ids])[len(ids) // 2]]
        c = sens[i]
        ax.plot(clean[i, :, c], color="tab:green", lw=2.5, alpha=0.5, label="clean (truth)")
        ax.plot(X[i, :, c], color="tab:red", lw=1, label="faulty reading")
        ax.plot(fixed[i, :, c], color="tab:blue", lw=1.3, label="repaired")
        ax.set_title(f"{FAULT_TYPES[k]} on {SENSORS[c]}  (detected: {FAULT_TYPES[pt[i]]})\n"
                     f"NRMSE {before[i]:.2f} -> {after[i]:.2f}", fontsize=10)
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    name = "repair_examples_nn.png" if args.repair == "nn" else "repair_examples.png"
    path = os.path.join(args.out, name)
    fig.savefig(path, dpi=120)
    print(f"Plot saved to {path}")


if __name__ == "__main__":
    main()
