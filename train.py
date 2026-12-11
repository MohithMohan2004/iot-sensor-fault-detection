"""Train FaultNet (CNN) or FaultTransformer on synthetic IoT sensor data.

    python train.py --epochs 20 --n-train 20000
    python train.py --arch transformer --epochs 30
    python train.py --arch sensor_transformer
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from iot_fault.data import FAULT_TYPES, SENSORS, Normalizer, generate_dataset
from iot_fault.model import ARCHS, build_model

# Settings each arch trains best with; any flag given on the command line wins.
ARCH_DEFAULTS = {
    "cnn": dict(epochs=20, lr=2e-3, weight_decay=1e-4, label_smoothing=0.0, clip=0.0),
    "transformer": dict(epochs=20, lr=2e-3, weight_decay=1e-4, label_smoothing=0.0, clip=0.0),
    "sensor_transformer": dict(epochs=30, lr=1e-3, weight_decay=0.05, label_smoothing=0.05,
                               clip=1.0),
}
# the textbook architectures in iot_fault/popular.py share the sensor_transformer recipe
for _a in ("vanilla", "bert", "itransformer"):
    ARCH_DEFAULTS[_a] = ARCH_DEFAULTS["sensor_transformer"]


def make_loader(X, yt, ys, norm, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(norm(X)), torch.from_numpy(yt), torch.from_numpy(ys))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct_t = correct_s = total = 0
    for x, yt, ys in loader:
        x, yt, ys = x.to(device), yt.to(device), ys.to(device)
        lt, ls = model(x)
        correct_t += (lt.argmax(1) == yt).sum().item()
        correct_s += (ls.argmax(1) == ys).sum().item()
        total += len(x)
    return correct_t / total, correct_s / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--n-val", type=int, default=4000)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--label-smoothing", type=float)
    p.add_argument("--clip", type=float, help="max grad norm, 0 = off")
    p.add_argument("--threads", type=int, default=0, help="CPU threads, 0 = torch default")
    p.add_argument("--out", help="default: checkpoints, or checkpoints_realistic with --data realistic")
    p.add_argument("--data", choices=["synthetic", "realistic"], default="synthetic",
                   help="realistic: the 70 %% part of data/realistic_10k.npz (iot_fault/realistic.py)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default="{}", help="JSON model settings, e.g. '{\"dropout\": 0.2}'")
    p.add_argument("--arch", choices=list(ARCHS), default="cnn")
    args = p.parse_args()
    for k, v in ARCH_DEFAULTS[args.arch].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.threads:
        torch.set_num_threads(args.threads)
    args.out = args.out or ("checkpoints_realistic" if args.data == "realistic" else "checkpoints")
    # cnn keeps the original file names; other archs get their own
    ckpt_name = "faultnet.pt" if args.arch == "cnn" else f"faultnet_{args.arch}.pt"
    hist_name = "history.json" if args.arch == "cnn" else f"history_{args.arch}.json"

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.data == "realistic":
        from iot_fault.realistic import load_realistic
        tr, va = load_realistic("train"), load_realistic("val")
        Xtr, yttr, ystr = tr["X"], tr["y_type"], tr["y_sensor"]
        Xva, ytva, ysva = va["X"], va["y_type"], va["y_sensor"]
        print(f"Realistic data: {len(Xtr)} train / {len(Xva)} validation windows")
    else:
        print("Generating data...")
        Xtr, yttr, ystr = generate_dataset(args.n_train, seed=args.seed)
        Xva, ytva, ysva = generate_dataset(args.n_val, seed=args.seed + 1)
    norm = Normalizer().fit(Xtr)
    train_dl = make_loader(Xtr, yttr, ystr, norm, args.batch_size, True)
    val_dl = make_loader(Xva, ytva, ysva, norm, args.batch_size, False)

    config = json.loads(args.config)
    model = build_model(args.arch, len(SENSORS), len(FAULT_TYPES), **config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    print(f"Arch: {args.arch}  params: {sum(p.numel() for p in model.parameters()):,}  device: {device}")

    os.makedirs(args.out, exist_ok=True)
    best = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, yt, ys in train_dl:
            x, yt, ys = x.to(device), yt.to(device), ys.to(device)
            lt, ls = model(x)
            loss = ce(lt, yt) + ce(ls, ys)
            opt.zero_grad()
            loss.backward()
            if args.clip:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            running += loss.item() * len(x)
        train_loss = running / len(train_dl.dataset)
        acc_t, acc_s = evaluate(model, val_dl, device)
        history.append({"epoch": epoch, "loss": train_loss, "val_type_acc": acc_t, "val_sensor_acc": acc_s})
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val fault-type acc {acc_t:.4f}  "
              f"val sensor acc {acc_s:.4f}")

        score = acc_t + acc_s
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "normalizer": norm.state_dict(),
                        "sensors": SENSORS, "fault_types": FAULT_TYPES, "arch": args.arch,
                        "config": config},
                       os.path.join(args.out, ckpt_name))

    with open(os.path.join(args.out, hist_name), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved best model to {args.out}/{ckpt_name}")


if __name__ == "__main__":
    main()
