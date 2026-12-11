"""Train a generative transformer (FaultGPT or FaultT5) to detect and repair sensor faults.

    python train_generative.py --arch t5  --threads 2
    python train_generative.py --arch gpt --threads 2
    python train_generative.py --arch gpt2    --threads 4   # pretrained GPT-2, fine-tuned
    python train_generative.py --arch chronos --threads 4   # pretrained Chronos-T5, fine-tuned

Same data as train.py (training seed 0, validation seed 1, 20k / 4k windows), so the
results compare directly with the discriminative models. One model learns both jobs:
writing the label tokens (fault type, faulty sensor, and for FaultGPT the onset step)
and writing the clean readings of the faulty sensor.

After every epoch it records validation accuracy, per-fault recall, the median repair
NRMSE (repair given the true labels) and the model's probabilities on six fixed
examples, so demo_generative.py can show how the model learned.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from iot_fault.data import FAULT_TYPES, SENSORS, Normalizer, generate_dataset
from iot_fault.generative import (GEN_ARCHS, PRETRAINED_ARCHS, FaultGPT, build_generative, detect_batch,
                                  first_corrupted, repair_batch_gen)
from iot_fault.repair_net import fit_scale

ARCH_DEFAULTS = {
    "gpt": dict(epochs=16, lr=1e-3),
    "t5": dict(epochs=20, lr=1e-3),
    # pretrained: layers get lr / 10 (param_groups); a laptop CPU needs ~20 s per step, so
    # they see 8k windows for 4 epochs (pretrained models should need less data)
    "gpt2": dict(epochs=4, lr=5e-4, n_train=8000, n_val=2000, batch_size=64),
    "chronos": dict(epochs=4, lr=5e-4, n_train=8000, n_val=2000, batch_size=64),
}


def nrmse(x, clean, sensor_idx):
    idx = np.arange(len(x))
    a, b = x[idx, :, sensor_idx], clean[idx, :, sensor_idx]
    return np.sqrt(((a - b) ** 2).mean(1)) / (b.std(1) + 1e-6)


def pick_examples(yt, ys):
    """One example per fault type, on different sensors where possible (as in demo.py)."""
    idx = [np.where(yt == 0)[0][0]]
    for k in range(1, len(FAULT_TYPES)):
        want = (k - 1) % len(SENSORS) + 1
        cand = np.where((yt == k) & (ys == want))[0]
        idx.append(cand[0] if len(cand) else np.where(yt == k)[0][0])
    return np.array(idx)


@torch.no_grad()
def validate(model, Xva, ytva, ysva, onva, Cva, rep_idx, ex):
    pt, ps, po = detect_batch(model, Xva)
    res = {"val_type_acc": float((pt == ytva).mean()), "val_sensor_acc": float((ps == ysva).mean()),
           "recall": [float((pt[ytva == k] == k).mean()) for k in range(len(FAULT_TYPES))]}
    if po is not None:
        f = ysva > 0
        res["val_onset_within4"] = float((np.abs(po[f] - onva[f]) <= 4).mean())
    # repair with the true labels, on a fixed subset of faulty windows
    i = rep_idx
    fixed = repair_batch_gen(model, Xva[i], ytva[i], ysva[i], onva[i])
    e = nrmse(fixed, Cva[i], ysva[i] - 1)
    res["val_repair_nrmse"] = float(np.median(e))
    res["repair_by_type"] = {FAULT_TYPES[k]: float(np.median(e[ytva[i] == k]))
                             for k in range(1, len(FAULT_TYPES))}
    lt, ls = model(torch.from_numpy(Xva[ex]))[:2]
    res["example_type_prob"] = lt.softmax(1).tolist()
    res["example_sensor_prob"] = ls.softmax(1).tolist()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=list(GEN_ARCHS) + list(PRETRAINED_ARCHS), default="t5")
    p.add_argument("--n-train", type=int)
    p.add_argument("--n-val", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", help="default: checkpoints, or checkpoints_realistic with --data realistic")
    p.add_argument("--data", choices=["synthetic", "realistic"], default="synthetic",
                   help="realistic: the 70 %% part of data/realistic_10k.npz (iot_fault/realistic.py)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default="{}", help="JSON model settings, e.g. '{\"dropout\": 0.1}'")
    args = p.parse_args()
    for k, v in {"n_train": 20000, "n_val": 4000, "batch_size": 128, **ARCH_DEFAULTS[args.arch]}.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    print("Generating data...")
    args.out = args.out or ("checkpoints_realistic" if args.data == "realistic" else "checkpoints")
    if args.data == "realistic":
        from iot_fault.realistic import load_realistic
        tr, va = load_realistic("train"), load_realistic("val")
        Xtr, yttr, ystr, Ctr = tr["X"], tr["y_type"], tr["y_sensor"], tr["clean"]
        Xva, ytva, ysva, Cva = va["X"], va["y_type"], va["y_sensor"], va["clean"]
        print(f"Realistic data: {len(Xtr)} train / {len(Xva)} validation windows")
    else:
        Xtr, yttr, ystr, Ctr = generate_dataset(args.n_train, seed=args.seed, return_clean=True)
        Xva, ytva, ysva, Cva = generate_dataset(args.n_val, seed=args.seed + 1, return_clean=True)
    ontr, onva = first_corrupted(Xtr, Ctr, ystr), first_corrupted(Xva, Cva, ysva)
    norm = Normalizer().fit(Xtr)

    config = json.loads(args.config)
    model = build_generative(args.arch, len(SENSORS), len(FAULT_TYPES), **config)
    model.set_stats(norm.mean, norm.std, fit_scale(Ctr))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Arch: {args.arch}  params: {n_params:,}")

    dl = DataLoader(TensorDataset(*(torch.from_numpy(a) for a in (Xtr, yttr, ystr, ontr, Ctr))),
                    batch_size=args.batch_size, shuffle=True)
    groups = model.param_groups(args.lr) if hasattr(model, "param_groups") else \
        [{"params": list(model.parameters()), "lr": args.lr}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=args.epochs * len(dl),
                                                pct_start=0.15)
    faulty_va = np.where(ysva > 0)[0]
    rep_idx = np.sort(rng.choice(faulty_va, size=min(500, len(faulty_va)), replace=False))
    ex = pick_examples(ytva, ysva)

    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, f"generative_{args.arch}.pt")
    history = [{"epoch": 0, **validate(model, Xva, ytva, ysva, onva, Cva, rep_idx, ex)}]
    history[0]["example_idx"] = ex.tolist()
    best = -np.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        sums = {"det": 0.0, "rep": 0.0}
        for x, yt, ys, on, cl in dl:
            sidx = (ys - 1).clamp(min=0)
            clean_col = model.column_units(cl, sidx, clamp=False)
            out = model.loss(x, yt, ys, on, clean_col)
            opt.zero_grad()
            out["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k in sums:
                sums[k] += (out[k].item() if k in out else 0.0) * len(x)
        train_time = time.time() - t0
        res = validate(model, Xva, ytva, ysva, onva, Cva, rep_idx, ex)
        rec = {"epoch": epoch, "loss_det": sums["det"] / len(Xtr), "loss_rep": sums["rep"] / len(Xtr),
               "train_sec": train_time, **res}
        history.append(rec)
        extra = f"  onset±4 {res['val_onset_within4']:.3f}" if "val_onset_within4" in res else ""
        print(f"epoch {epoch:3d}  det {rec['loss_det']:.4f}  rep {rec['loss_rep']:.4f}  "
              f"val type {res['val_type_acc']:.4f}  sensor {res['val_sensor_acc']:.4f}{extra}  "
              f"repair NRMSE {res['val_repair_nrmse']:.3f}  ({train_time:.0f}s)", flush=True)
        score = res["val_type_acc"] + res["val_sensor_acc"] - 0.2 * res["val_repair_nrmse"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "arch": args.arch, "config": {**config, **getattr(model, "config_ckpt", {})},
                        "sensors": SENSORS, "fault_types": FAULT_TYPES, "epoch": epoch},
                       ckpt_path)
        with open(os.path.join(args.out, f"history_generative_{args.arch}.json"), "w") as f:
            json.dump(history, f, indent=1)
    print(f"Saved best model to {ckpt_path}")


if __name__ == "__main__":
    main()
