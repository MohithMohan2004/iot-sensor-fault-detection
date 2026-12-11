"""Train RepairNet to rebuild the clean signal of a faulty sensor.

    python train_repair.py --epochs 20

Trains on faulty windows only, with the true fault type and sensor as input
(the detector supplies them at test time). A small share of the fault-type
labels are swapped for a random one during training, so a wrong detector
guess doesn't throw the repair off completely.
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from iot_fault.data import FAULT_TYPES, SENSORS, generate_dataset
from iot_fault.repair_net import RepairNet, fit_scale


def make_loader(X, clean, yt, ys, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(clean),
                       torch.from_numpy(yt), torch.from_numpy(ys - 1))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def faulty_only(n, seed):
    X, yt, ys, clean = generate_dataset(n, normal_frac=0.0, seed=seed, return_clean=True)
    return X, clean, yt, ys


def target(net, x, clean, sensor):
    """Clean signal of the faulty sensor, in the network's scaled units."""
    B, T, _ = x.shape
    idx = sensor[:, None, None].expand(B, T, 1)
    offset = net._offset(x).gather(2, idx[:, :1])[..., 0]
    return (clean.gather(2, idx)[..., 0] - offset) / net.scale[sensor][:, None]


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    errs, types = [], []
    for x, clean, yt, ys in loader:
        x, clean, yt, ys = x.to(device), clean.to(device), yt.to(device), ys.to(device)
        rep = net.repair(x, yt, ys)
        truth = clean.gather(2, ys[:, None, None].expand(-1, x.shape[1], 1))[..., 0]
        errs.append((((rep - truth) ** 2).mean(1).sqrt() / (truth.std(1) + 1e-6)).cpu())
        types.append(yt.cpu())
    errs, types = torch.cat(errs), torch.cat(types)
    per_type = {FAULT_TYPES[k]: errs[types == k].median().item() for k in range(1, len(FAULT_TYPES))}
    return errs.median().item(), per_type


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--n-val", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--label-noise", type=float, default=0.1,
                   help="share of training windows given a random fault type")
    p.add_argument("--out", help="default: checkpoints, or checkpoints_realistic with --data realistic")
    p.add_argument("--data", choices=["synthetic", "realistic"], default="synthetic",
                   help="realistic: the 70 %% part of data/realistic_10k.npz (iot_fault/realistic.py)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--config", default="{}", help="JSON RepairNet settings (d_model, n_layers, dropout)")
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    args.out = args.out or ("checkpoints_realistic" if args.data == "realistic" else "checkpoints")
    if args.data == "realistic":
        from iot_fault.realistic import load_realistic

        def faulty_part(part):
            d = load_realistic(part)
            f = d["y_type"] != 0
            return d["X"][f], d["clean"][f], d["y_type"][f], d["y_sensor"][f]
        Xtr, Ctr, yttr, ystr = faulty_part("train")
        Xva, Cva, ytva, ysva = faulty_part("val")
        print(f"Realistic data: {len(Xtr)} train / {len(Xva)} validation faulty windows")
    else:
        print("Generating data...")
        Xtr, Ctr, yttr, ystr = faulty_only(args.n_train, args.seed + 100)
        Xva, Cva, ytva, ysva = faulty_only(args.n_val, args.seed + 101)
    train_dl = make_loader(Xtr, Ctr, yttr, ystr, args.batch_size, True)
    val_dl = make_loader(Xva, Cva, ytva, ysva, 512, False)

    config = json.loads(args.config)
    net = RepairNet(len(SENSORS), len(FAULT_TYPES), **config)
    net.set_scale(fit_scale(Ctr))
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    print(f"RepairNet params: {sum(p.numel() for p in net.parameters()):,}  device: {device}")
    print(f"Sensor scales: {dict(zip(SENSORS, np.round(net.scale.cpu().numpy(), 3)))}")

    os.makedirs(args.out, exist_ok=True)
    best, history = np.inf, []
    for epoch in range(1, args.epochs + 1):
        net.train()
        running = 0.0
        for x, clean, yt, ys in train_dl:
            x, clean, yt, ys = x.to(device), clean.to(device), yt.to(device), ys.to(device)
            flip = torch.rand(len(yt), device=device) < args.label_noise
            yt = torch.where(flip, torch.randint_like(yt, 1, len(FAULT_TYPES)), yt)
            tgt = target(net, x, clean, ys)
            repaired, value, _ = net(x, yt, ys)
            # main loss on the blended output; a small one on `value` keeps it sensible everywhere
            loss = ((repaired - tgt) ** 2).mean() + 0.1 * ((value - tgt) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn_utils_clip(net)
            opt.step()
            sched.step()
            running += loss.item() * len(x)
        train_loss = running / len(train_dl.dataset)
        med, per_type = evaluate(net, val_dl, device)
        history.append({"epoch": epoch, "loss": train_loss, "val_median_nrmse": med, **per_type})
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val median NRMSE {med:.3f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in per_type.items()))
        if med < best:
            best = med
            torch.save({"model": net.state_dict(), "config": config,
                        "sensors": SENSORS, "fault_types": FAULT_TYPES},
                       os.path.join(args.out, "repairnet.pt"))

    with open(os.path.join(args.out, "history_repair.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved best model to {args.out}/repairnet.pt")


def nn_utils_clip(net, max_norm=1.0):
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm)


if __name__ == "__main__":
    main()
