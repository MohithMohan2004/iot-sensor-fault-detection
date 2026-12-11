"""Demonstration: how the network learns to recognise each kind of sensor fault.

Trains a fresh model and, after every epoch, records:
  * how well it recognises each fault type (recall per class)
  * its predicted probabilities on one fixed example of each fault

Then produces:
  demo/1_fault_gallery.png     what each fault does to the signal
  demo/2_learning_per_fault.png  which faults it learns first / last
  demo/3_adaptation.png        its guesses on each example: untrained -> trained,
                               plus where in the signal it "looks" (saliency)

    python demo.py            # ~2 minutes on CPU
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from iot_fault.data import FAULT_TYPES, SENSORS, generate_dataset
from iot_fault.model import FaultNet

OUT = "demo"
COLORS = ["#4C72B0", "#55A868", "#8172B2", "#DD8452"]
SENSOR_NAMES = ["none"] + SENSORS


def view(x):
    """Per-window, per-sensor scaling (what the model sees)."""
    return (x - x.mean(0)) / (x.std(0) + 1e-3)


@torch.no_grad()
def per_class_recall(model, X, yt):
    model.eval()
    pred = model(X)[0].argmax(1).numpy()
    return np.array([(pred[yt == k] == k).mean() for k in range(len(FAULT_TYPES))])


@torch.no_grad()
def probs(model, X):
    model.eval()
    lt, ls = model(X)
    return lt.softmax(1).numpy(), ls.softmax(1).numpy()


def saliency(model, x, target):
    """|d logit_target / d input|: which time steps drove the decision."""
    model.eval()
    x = x.clone().requires_grad_(True)
    lt, _ = model(x)
    lt[torch.arange(len(x)), target].sum().backward()
    return x.grad.abs().numpy()


def pick_examples(X, yt, ys):
    """One example per fault type, on different sensors where possible."""
    idx = [np.where(yt == 0)[0][0]]
    for k in range(1, len(FAULT_TYPES)):
        want_sensor = (k - 1) % len(SENSORS) + 1
        cand = np.where((yt == k) & (ys == want_sensor))[0]
        idx.append(cand[0] if len(cand) else np.where(yt == k)[0][0])
    return np.array(idx)


def plot_signal(ax, x, faulty, sal=None):
    xn = view(x)
    gap = 5
    for c, name in enumerate(SENSORS):
        off = (len(SENSORS) - 1 - c) * gap
        is_faulty = faulty == c + 1
        ax.plot(xn[:, c] + off, color="#C44E52" if is_faulty else COLORS[c],
                lw=1.6 if is_faulty else 0.9, alpha=1 if is_faulty or faulty == 0 else 0.45)
        ax.text(-3, off, name, ha="right", va="center", fontsize=7,
                color="#C44E52" if is_faulty else "0.3", fontweight="bold" if is_faulty else None)
    if sal is not None:
        s = sal.sum(1)
        s = s / (s.max() + 1e-9)
        ymin, ymax = -gap * 0.8, (len(SENSORS) - 1) * gap + gap * 0.8
        ax.imshow(s[None, :], aspect="auto", cmap="Oranges", alpha=0.45,
                  extent=(0, len(s), ymin, ymax), vmin=0, vmax=1, zorder=0)
        ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xlim(0, x.shape[0])
    ax.tick_params(labelsize=7)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(args.seed)

    Xtr, yttr, ystr = generate_dataset(args.n_train, seed=args.seed)
    Xva, ytva, ysva = generate_dataset(3000, seed=args.seed + 1)
    ex = pick_examples(Xva, ytva, ysva)
    Xva_t, Xex_t = torch.from_numpy(Xva), torch.from_numpy(Xva[ex])

    # ---------- 1. fault gallery ----------
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, i in zip(axes.flat, ex):
        plot_signal(ax, Xva[i], ysva[i])
        ax.set_title(f"{FAULT_TYPES[ytva[i]].upper()}"
                     + (f"  (on {SENSOR_NAMES[ysva[i]]})" if ytva[i] else ""), fontsize=11)
    fig.suptitle("What each fault looks like (faulty sensor in red, each sensor scaled within the window)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/1_fault_gallery.png", dpi=120)
    plt.close(fig)

    # ---------- train, recording progress ----------
    model = FaultNet(len(SENSORS), len(FAULT_TYPES))
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(yttr),
                                  torch.from_numpy(ystr)), batch_size=128, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.epochs * len(dl))
    ce = nn.CrossEntropyLoss()

    recall_hist = [per_class_recall(model, Xva_t, ytva)]
    prob_hist = [probs(model, Xex_t)]
    print("epoch  " + "  ".join(f"{f:>7s}" for f in FAULT_TYPES))
    print("  0    " + "  ".join(f"{r:7.2f}" for r in recall_hist[-1]))
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, yt, ys in dl:
            lt, ls = model(x)
            loss = ce(lt, yt) + ce(ls, ys)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        recall_hist.append(per_class_recall(model, Xva_t, ytva))
        prob_hist.append(probs(model, Xex_t))
        print(f"{epoch:3d}    " + "  ".join(f"{r:7.2f}" for r in recall_hist[-1]))

    # ---------- 2. per-fault learning curves ----------
    R = np.array(recall_hist)
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, name in enumerate(FAULT_TYPES):
        ax.plot(range(len(R)), R[:, k], marker="o", ms=4, lw=2, label=name)
    ax.set_xlabel("epoch (0 = untrained)")
    ax.set_ylabel("recall (share of this fault correctly identified)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, loc="lower right")
    ax.set_title("How quickly the network learns each fault type")
    fig.tight_layout()
    fig.savefig(f"{OUT}/2_learning_per_fault.png", dpi=120)
    plt.close(fig)

    # ---------- 3. adaptation grid ----------
    snaps = sorted({0, 1, max(2, args.epochs // 3), args.epochs})
    sal = saliency(model, Xex_t, torch.from_numpy(ytva[ex]))
    fig, axes = plt.subplots(len(ex), 1 + len(snaps), figsize=(4.2 + 2.6 * len(snaps), 2.1 * len(ex)),
                             gridspec_kw={"width_ratios": [2.2] + [1] * len(snaps)})
    for r, i in enumerate(ex):
        plot_signal(axes[r, 0], Xva[i], ysva[i], sal[r])
        axes[r, 0].set_title(f"{FAULT_TYPES[ytva[i]]}"
                             + (f" on {SENSOR_NAMES[ysva[i]]}" if ytva[i] else "")
                             + "  (orange = where trained net looks)", fontsize=8)
        for c, e in enumerate(snaps):
            ax = axes[r, c + 1]
            pt, ps = prob_hist[e][0][r], prob_hist[e][1][r]
            colors = ["#55A868" if k == ytva[i] else "0.75" for k in range(len(FAULT_TYPES))]
            ax.barh(range(len(FAULT_TYPES)), pt, color=colors)
            ax.set_xlim(0, 1)
            ax.invert_yaxis()
            ax.set_yticks(range(len(FAULT_TYPES)))
            ax.set_yticklabels(FAULT_TYPES if c == 0 else [], fontsize=7)
            ax.tick_params(axis="x", labelsize=6)
            guess = FAULT_TYPES[pt.argmax()]
            ok = pt.argmax() == ytva[i] and ps.argmax() == ysva[i]
            ax.set_title(f"{'untrained' if e == 0 else f'epoch {e}'}\n"
                         f"→ {guess} @ {SENSOR_NAMES[ps.argmax()]} {'✓' if ok else '✗'}",
                         fontsize=7.5, color="#2a7a3a" if ok else "#b03030")
    fig.suptitle("The network's guess for each example as training progresses (green bar = correct answer)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/3_adaptation.png", dpi=110)
    plt.close(fig)
    print(f"Saved figures to {OUT}/")


if __name__ == "__main__":
    main()
