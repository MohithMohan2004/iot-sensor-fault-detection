"""Evaluate a trained FaultNet on a fresh held-out test set.

    python evaluate.py --ckpt checkpoints/faultnet.pt
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from iot_fault.data import FAULT_TYPES, SENSORS, Normalizer, generate_dataset
from iot_fault.model import build_model


def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    # old checkpoints have no "arch" key: they are the CNN
    model = build_model(ckpt.get("arch", "cnn"), len(ckpt["sensors"]), len(ckpt["fault_types"]),
                        **ckpt.get("config", {}))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, Normalizer.from_state(ckpt["normalizer"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/faultnet.pt")
    p.add_argument("--n-test", type=int, default=5000)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    model, norm = load_model(args.ckpt)
    X, yt, ys = generate_dataset(args.n_test, seed=args.seed)
    with torch.no_grad():
        lt, ls = model(torch.from_numpy(norm(X)))
    pt, ps = lt.argmax(1).numpy(), ls.argmax(1).numpy()

    sensor_names = ["none"] + SENSORS
    print("=== Fault type ===")
    print(classification_report(yt, pt, target_names=FAULT_TYPES, digits=3))
    print("=== Faulty sensor ===")
    print(classification_report(ys, ps, target_names=sensor_names, digits=3))

    # Binary view: did we catch that *something* is wrong?
    true_fault, pred_fault = yt != 0, pt != 0
    tp = (true_fault & pred_fault).sum()
    print(f"Fault detection  recall {tp / true_fault.sum():.3f}  "
          f"precision {tp / max(pred_fault.sum(), 1):.3f}  "
          f"false-alarm rate {(pred_fault & ~true_fault).sum() / (~true_fault).sum():.3f}")

    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (y, pr, names, title) in zip(axes, [
        (yt, pt, FAULT_TYPES, "Fault type"),
        (ys, ps, sensor_names, "Faulty sensor"),
    ]):
        cm = confusion_matrix(y, pr, labels=range(len(names)), normalize="true")
        ConfusionMatrixDisplay(cm, display_labels=names).plot(
            ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "confusion_matrices.png"), dpi=120)

    # A few example windows with predictions
    fig, axes = plt.subplots(3, 2, figsize=(13, 9))
    idx = [np.where(yt == k)[0][0] for k in range(len(FAULT_TYPES))]
    for ax, i in zip(axes.flat, idx):
        xn = (X[i] - X[i].mean(0)) / (X[i].std(0) + 1e-3)  # same view the model uses
        for c, name in enumerate(SENSORS):
            ax.plot(xn[:, c], label=name, lw=1)
        ax.set_title(f"true: {FAULT_TYPES[yt[i]]} @ {sensor_names[ys[i]]}  |  "
                     f"pred: {FAULT_TYPES[pt[i]]} @ {sensor_names[ps[i]]}", fontsize=9)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "examples.png"), dpi=120)
    print(f"Plots saved to {args.out}/")


if __name__ == "__main__":
    main()
