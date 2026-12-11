"""More inferences and results, with the generative models next to everything else.

Run after train_generative.py and benchmark.py:

    python demo_generative.py

Writes to demo/ (figures 1-3 come from demo.py and are left alone):

  4_generative_learning_per_fault.png  per-fault recall and repair error, epoch by epoch
  5a_adaptation_gpt.png                FaultGPT's guesses on 6 examples as it trains
  5b_adaptation_t5.png                 the same for FaultT5
  6_what_the_models_write.png          the tokens each model writes, with probabilities,
                                       and FaultGPT's distribution over the onset step
  7_repair_gallery.png                 one typical window per fault, repaired by every method
  8_sampled_repairs.png                many sampled repairs: the generative models' uncertainty
  9_attention.png                      where each model looks when it writes the fault type
  10_model_comparison.png              accuracy and repair error of every model and baseline
  11_confusion_generative.png          confusion matrices of the generative models
  12_repair_heatmap.png                repair error per fault x sensor, per method
  13_accuracy_vs_fault_length.png      how accuracy depends on how long the fault has lasted
  14_inference_gallery.png             24 random test windows, three models' answers each
  15_error_cases.png                   windows the generative models got wrong
  16_calibration.png                   are the models' confidences and intervals honest?
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from iot_fault.data import FAULT_TYPES, SENSORS, generate_dataset
from iot_fault.generative import FaultGPT, first_corrupted, load_generative

OUT = "demo"
SENSOR_NAMES = ["none"] + SENSORS
# categorical slots (validated reference palette), assigned in fixed order
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FAMILY = {"baseline": "#9a9a9a", "existing": SLOTS[0], "discriminative": SLOTS[0],
          "generative": SLOTS[1], "pretrained": SLOTS[2]}
SENSOR_COLORS = SLOTS[:4]
GOOD, BAD = "#2a7a3a", "#b03030"
TEXT2 = "#555555"
GPT, T5 = "FaultGPT (decoder-only)", "FaultT5 (encoder-decoder)"
ST = "SensorTransformer (axial)"
SEED = 12345

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                     "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": "#888888",
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": "#333333"})


def view(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-3)


def plot_signal(ax, x, faulty, heat=None, gap=5, heat_cmap="Oranges"):
    xn = view(x)
    for c, name in enumerate(SENSORS):
        off = (len(SENSORS) - 1 - c) * gap
        f = faulty == c + 1
        ax.plot(xn[:, c] + off, color="#C44E52" if f else SENSOR_COLORS[c], lw=1.6 if f else 0.9,
                alpha=1 if f or faulty == 0 else 0.45)
        ax.text(-3, off, name, ha="right", va="center", fontsize=7,
                color="#C44E52" if f else TEXT2, fontweight="bold" if f else None)
    ymin, ymax = -gap * 0.8, (len(SENSORS) - 1) * gap + gap * 0.8
    if heat is not None:
        h = np.asarray(heat, dtype=float)
        h = h / (h.max() + 1e-9)
        ax.imshow(h[None], aspect="auto", cmap=heat_cmap, alpha=0.5, extent=(0, x.shape[0], ymin, ymax),
                  vmin=0, vmax=1, zorder=0)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xlim(0, x.shape[0])
    ax.tick_params(labelsize=7)


def label(t, s):
    return FAULT_TYPES[t] + ("" if t == 0 else f" @ {SENSOR_NAMES[s]}")


def short(name):
    return name.split(" (")[0]


def save(fig, name, dpi=120):
    fig.savefig(os.path.join(OUT, name), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", os.path.join(OUT, name))


# --------------------------------------------------------------------------- 4 + 5: learning
def fig_learning(hist):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (name, h) in zip(axes[:2], hist.items()):
        R = np.array([e["recall"] for e in h])
        for k, f in enumerate(FAULT_TYPES):
            ax.plot(range(len(R)), R[:, k], marker="o", ms=3.5, lw=2, color=SLOTS[k], label=f)
        ax.set_title(f"{short(name)}: recall per fault type")
        ax.set_xlabel("epoch (0 = untrained)")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(-0.3, len(R) - 0.7)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("share of windows with this fault identified")
    axes[0].legend(ncol=3, fontsize=7, loc="lower right")
    ax = axes[2]
    for i, (name, h) in enumerate(hist.items()):
        ax.plot([e["epoch"] for e in h], [e["val_repair_nrmse"] for e in h], marker="o", ms=3.5, lw=2,
                color=SLOTS[i], label=short(name))
    ax.axhline(1.0, color="#999999", lw=1, ls="--")
    ax.text(0.2, 1.02, "≈ no better than ignoring the signal", fontsize=7, color=TEXT2, va="bottom")
    ax.set_title("Repair error while training (true labels given)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("median NRMSE on the faulty sensor")
    ax.set_ylim(0, None)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle("How the generative models learn: detection (writing the label) and repair (writing the signal)")
    fig.tight_layout()
    save(fig, "4_generative_learning_per_fault.png")


def fig_adaptation(name, h, Xva, ytva, ysva, fname):
    ex = h[0]["example_idx"]
    E = len(h) - 1
    snaps = sorted(e for e in {0, 1, max(2, E // 3), E} if e <= E)
    fig, axes = plt.subplots(len(ex), 1 + len(snaps), figsize=(4.2 + 2.6 * len(snaps), 2.1 * len(ex)),
                             gridspec_kw={"width_ratios": [2.2] + [1] * len(snaps)})
    for r, i in enumerate(ex):
        plot_signal(axes[r, 0], Xva[i], ysva[i])
        axes[r, 0].set_title(label(ytva[i], ysva[i]), fontsize=8)
        for c, e in enumerate(snaps):
            ax = axes[r, c + 1]
            pt = np.array(h[e]["example_type_prob"][r])
            ps = np.array(h[e]["example_sensor_prob"][r])
            ax.barh(range(len(FAULT_TYPES)), pt, color=["#55A868" if k == ytva[i] else "0.78"
                                                        for k in range(len(FAULT_TYPES))])
            ax.set_xlim(0, 1)
            ax.invert_yaxis()
            ax.set_yticks(range(len(FAULT_TYPES)))
            ax.set_yticklabels(FAULT_TYPES if c == 0 else [], fontsize=7)
            ax.tick_params(axis="x", labelsize=6)
            ok = pt.argmax() == ytva[i] and ps.argmax() == ysva[i]
            ax.set_title(f"{'untrained' if e == 0 else f'epoch {e}'}\n→ writes “{label(pt.argmax(), ps.argmax())}” "
                         f"{'✓' if ok else '✗'}", fontsize=7.5, color=GOOD if ok else BAD)
    fig.suptitle(f"{short(name)}: probability of each first token (fault type) as training progresses "
                 "(green bar = correct answer)", fontsize=11)
    fig.tight_layout()
    save(fig, fname, dpi=110)


# --------------------------------------------------------------------------- 6: written tokens
@torch.no_grad()
def fig_written_tokens(models, X, yt, ys, onset, ex):
    gpt, t5 = models[GPT], models[T5]
    x = torch.from_numpy(X[ex])
    lt_g, ls_g, lo_g = gpt.decode(x, return_scores=True)
    pt_g, ps_g, po_g = gpt.decode(x)
    lt_t, ls_t = t5.decode(x, return_scores=True)
    pt_t, ps_t = t5.decode(x)
    fig, axes = plt.subplots(3, 2, figsize=(15, 10.5))
    for ax, r in zip(axes.flat, range(len(ex))):
        i = ex[r]
        po = lo_g[r].softmax(0).numpy()
        heat = po[:X.shape[1]] if pt_g[r] != 0 else None
        plot_signal(ax, X[i], ys[i], heat=heat, heat_cmap="Purples")
        if yt[i] != 0:
            ax.axvline(onset[i], color="#333333", lw=1, ls="--")
            ax.text(onset[i] + 1, 17.5, "true onset", fontsize=7, color="#333333")
        g_prob_t = lt_g[r].exp()[pt_g[r]].item()
        g_prob_s = ls_g[r].exp()[ps_g[r]].item()
        t_prob_t = lt_t[r].exp()[pt_t[r]].item()
        t_prob_s = ls_t[r].exp()[ps_t[r]].item()
        on_txt = "none" if po_g[r] >= X.shape[1] else f"t={int(po_g[r])} ({po[po_g[r]]:.2f})"
        ok_g = pt_g[r] == yt[i] and ps_g[r] == ys[i]
        ok_t = pt_t[r] == yt[i] and ps_t[r] == ys[i]
        ax.set_title(f"truth: {label(yt[i], ys[i])}", fontsize=10)
        ax.text(0.0, -0.17, f"FaultGPT writes:  <SEP> → {FAULT_TYPES[pt_g[r]]} ({g_prob_t:.2f}) → "
                f"{SENSOR_NAMES[ps_g[r]]} ({g_prob_s:.2f}) → onset {on_txt}  {'✓' if ok_g else '✗'}",
                transform=ax.transAxes, fontsize=8.5, color=GOOD if ok_g else BAD, family="monospace")
        ax.text(0.0, -0.27, f"FaultT5  writes:  <BOS> → {FAULT_TYPES[pt_t[r]]} ({t_prob_t:.2f}) → "
                f"{SENSOR_NAMES[ps_t[r]]} ({t_prob_s:.2f})  {'✓' if ok_t else '✗'}",
                transform=ax.transAxes, fontsize=8.5, color=GOOD if ok_t else BAD, family="monospace")
    fig.suptitle("What the generative models write for each window. Purple shading = FaultGPT's probability "
                 "for each onset step (its third token); dashed line = true onset", fontsize=11)
    fig.tight_layout(h_pad=3.2)
    save(fig, "6_what_the_models_write.png")


# --------------------------------------------------------------------------- 7 + 8: repair
REPAIR_COLS = [(GPT, "FaultGPT"), (T5, "FaultT5"), ("Rule-based model fitting (repair.py)", "Rule-based (repair.py)"),
               ("RepairNet (transformer regressor)", "RepairNet"),
               ("Chronos-2 zero-shot (+ other sensors)", "Chronos-2 zero-shot")]


@torch.no_grad()
def gen_band(model, x, t, s, on):
    xs = torch.from_numpy(x[None])
    ft, sv = torch.tensor([t]), torch.tensor([s])
    if isinstance(model, FaultGPT):
        col, sig = model.generate_repair(xs, ft, sv, torch.tensor([max(on - 4, 16)]))
    else:
        col, sig, _ = model.generate_repair(xs, ft, sv)
    return col[0].numpy(), sig[0].numpy()


def fig_repair_gallery(P, models, bench):
    X, clean, yt, ys, on = P["rep_X"], P["rep_clean"], P["rep_yt"], P["rep_ys"], P["rep_onset"]
    cols = [(k, lab) for k, lab in REPAIR_COLS if f"repair_oracle_{k}" in P]
    sens = np.maximum(ys - 1, 0)
    ref = P[f"repair_oracle_{T5}"]
    err_ref = np.sqrt(((ref - clean[np.arange(len(X)), :, sens]) ** 2).mean(1)) / clean[np.arange(len(X)), :, sens].std(1)
    fig, axes = plt.subplots(5, len(cols), figsize=(3.6 * len(cols), 12.5), sharex=True)
    for r, k in enumerate(range(1, len(FAULT_TYPES))):
        ids = np.where(yt == k)[0]
        i = ids[np.argsort(err_ref[ids])[len(ids) // 2]]          # a typical window, not a cherry-pick
        c = sens[i]
        truth = clean[i, :, c]
        for j, (key, lab) in enumerate(cols):
            ax = axes[r, j]
            rep = P[f"repair_oracle_{key}"][i]
            ax.plot(truth, color="#55A868", lw=2.6, alpha=0.55, label="clean (truth)")
            meas = X[i, :, c]
            lo, hi = truth.min(), truth.max()
            pad = 0.6 * (hi - lo) + 1e-6
            ax.plot(np.clip(meas, lo - 2 * pad, hi + 2 * pad), color="#d04040", lw=0.9, alpha=0.8, label="faulty reading")
            if key in models:
                col, sig = gen_band(models[key], X[i], k, c, on[i])
                ax.fill_between(np.arange(len(col)), col - 1.645 * sig, col + 1.645 * sig, color=SLOTS[1],
                                alpha=0.25, lw=0, label="90% interval")
            ax.plot(rep, color=SLOTS[0], lw=1.3, label="repaired")
            ax.axvline(on[i], color="#999999", lw=0.8, ls=":")
            e = np.sqrt(((rep - truth) ** 2).mean()) / truth.std()
            ax.set_ylim(lo - pad, hi + pad)
            if r == 0:
                ax.set_title(lab, fontsize=10, fontweight="bold")
            ax.text(0.02, 0.96, f"NRMSE {e:.2f}", transform=ax.transAxes, fontsize=8, va="top",
                    bbox=dict(fc="white", ec="none", alpha=0.8))
            if j == 0:
                ax.set_ylabel(f"{FAULT_TYPES[k]}\non {SENSORS[c]}", fontsize=10)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Repair of one typical window per fault (median FaultT5 error), every method given the true "
                 "labels. Dotted line = fault onset; readings far off-scale (dropout) are clipped",
                 fontsize=11)
    fig.tight_layout()
    save(fig, "7_repair_gallery.png", dpi=110)


@torch.no_grad()
def fig_sampled(P, models, n=30):
    X, clean, yt, ys, on = P["rep_X"], P["rep_clean"], P["rep_yt"], P["rep_ys"], P["rep_onset"]
    cases = []
    for k, c in [(1, 0), (5, 1), (2, 3), (4, 2)]:               # stuck temp, dropout hum, drift vib, noise pres
        ids = np.where((yt == k) & (ys == c + 1))[0]
        if len(ids):
            cases.append(ids[len(ids) // 3])
    fig, axes = plt.subplots(len(cases), 2, figsize=(14, 3.0 * len(cases)), sharex=True)
    torch.manual_seed(0)
    for r, i in enumerate(cases):
        k, c = yt[i], ys[i] - 1
        truth = clean[i, :, c]
        for j, name in enumerate([GPT, T5]):
            ax = axes[r, j]
            m = models[name]
            xs = torch.from_numpy(np.repeat(X[i][None], n, 0))
            ft, sv = torch.full((n,), int(k)), torch.full((n,), int(c))
            if isinstance(m, FaultGPT):
                samp, _ = m.generate_repair(xs, ft, sv, torch.full((n,), max(on[i] - 4, 16)), sample=True)
            else:
                samp, _, _ = m.generate_repair(xs, ft, sv, sample=True)
            samp = samp.numpy()
            for s_ in samp:
                ax.plot(s_, color=SLOTS[1], lw=0.6, alpha=0.25)
            ax.plot(samp.mean(0), color=SLOTS[0], lw=1.5, label="mean of samples")
            ax.plot(truth, color="#2c7a3c", lw=2.2, alpha=0.8, label="clean (truth)")
            lo, hi = truth.min(), truth.max()
            pad = 0.7 * (hi - lo) + 1e-6
            ax.plot(np.clip(X[i, :, c], lo - 2 * pad, hi + 2 * pad), color="#d04040", lw=0.8, alpha=0.7,
                    label="faulty reading")
            ax.axvline(on[i], color="#999999", lw=0.8, ls=":")
            ax.set_ylim(lo - pad, hi + pad)
            inside = (np.abs(samp - truth).mean(1) < np.abs(samp.mean(0) - truth).mean() * 3).mean()
            ax.set_title(f"{short(name)}: {FAULT_TYPES[k]} on {SENSORS[c]}  ({n} samples)", fontsize=9.5)
            if r == 0 and j == 0:
                ax.plot([], [], color=SLOTS[1], lw=1, label="one sampled repair")
                ax.legend(fontsize=7, loc="lower left", ncol=2)
    fig.suptitle("Generative repair is a distribution: each orange line is one plausible clean signal the model "
                 "can write. Wide fan = the data can't pin it down", fontsize=11)
    fig.tight_layout()
    save(fig, "8_sampled_repairs.png", dpi=110)


# --------------------------------------------------------------------------- 9: attention
@torch.no_grad()
def fig_attention(models, X, yt, ys, ex):
    gpt, t5 = models[GPT], models[T5]
    x = torch.from_numpy(X[ex])
    for blk in gpt.blocks:
        blk.attn.keep_attn = True
    pre = gpt._det_prefix(x)
    gpt._run(pre)
    # last layer, mean over heads, from the <SEP> token (which writes the fault type) to the 32 patches
    a_g = gpt.blocks[-1].attn.attn.mean(1)[:, -1, 1:-1].numpy()
    for blk in gpt.blocks:
        blk.attn.keep_attn = False
    for blk in t5.decoder:
        blk.xattn.keep_attn = True
    mem = t5.encode(x)
    pt, _ = t5.decode(x, mem=mem)
    seq = torch.cat([t5._bos(len(ex)), t5.tok(t5.type_off + pt)[:, None]], dim=1)
    t5._decode(seq, mem)
    a_t = np.mean([blk.xattn.attn.mean(1)[:, 0].numpy() for blk in t5.decoder], axis=0)   # BOS -> encoder
    for blk in t5.decoder:
        blk.xattn.keep_attn = False
    T = X.shape[1]
    fig, axes = plt.subplots(len(ex), 2, figsize=(14, 2.1 * len(ex)))
    for r, i in enumerate(ex):
        for j, (a, name) in enumerate([(a_g[r], "FaultGPT: <SEP> token, last layer"),
                                       (a_t[r], "FaultT5: decoder → encoder cross-attention")]):
            heat = np.repeat(a, T // len(a))
            plot_signal(axes[r, j], X[i], ys[i], heat=heat)
            axes[r, j].set_title(f"{label(yt[i], ys[i])}   |   {name}", fontsize=8.5)
    fig.suptitle("Where each model looks while writing the fault-type token (orange = attention weight, "
                 "averaged over heads)", fontsize=11)
    fig.tight_layout()
    save(fig, "9_attention.png", dpi=110)


# --------------------------------------------------------------------------- 10: comparison
def _hbar(ax, names, vals, errs, fams, fmt, xlabel, title, xlim=None):
    y = np.arange(len(names))
    ax.barh(y, vals, xerr=errs, color=[FAMILY[f] for f in fams], height=0.68, edgecolor="white", linewidth=2,
            error_kw=dict(ecolor="#444444", lw=1, capsize=2))
    for yi, v in zip(y, vals):
        ax.text(v, yi, " " + fmt(v), va="center", fontsize=7.5, color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if xlim:
        ax.set_xlim(*xlim)
    ax.xaxis.grid(True, alpha=0.25)


def fig_comparison(bench):
    det = {k: v for k, v in bench["detection"].items() if not v.get("binary_only")}
    names = sorted(det, key=lambda k: -det[k]["mean"]["joint_acc"])
    fams = [det[k]["family"] for k in names]
    fig = plt.figure(figsize=(19, 6.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.62, 1.05], wspace=0.06)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 3])]
    _hbar(axes[0], names, [100 * det[k]["mean"]["type_acc"] for k in names],
          [100 * det[k]["std"]["type_acc"] for k in names], fams, lambda v: f"{v:.1f}%",
          "accuracy % (mean ± std, 3 test sets)", "Fault type", (0, 108))
    _hbar(axes[1], names, [100 * det[k]["mean"]["sensor_acc"] for k in names],
          [100 * det[k]["std"]["sensor_acc"] for k in names], fams, lambda v: f"{v:.1f}%",
          "accuracy % (mean ± std, 3 test sets)", "Faulty sensor", (0, 108))
    axes[1].set_yticklabels([])
    rep = bench["repair_oracle"]
    rn = sorted(rep, key=lambda k: rep[k]["median_all"])
    fam_r = [rep[k]["family"] for k in rn]
    _hbar(axes[2], rn, [rep[k]["median_all"] for k in rn], None, fam_r, lambda v: f"{v:.2f}",
          "median NRMSE on the faulty sensor (lower is better)", "Repair (true labels given)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=FAMILY[f], label=lab) for f, lab in
                        [("baseline", "baseline"), ("discriminative", "discriminative / existing"),
                         ("generative", "generative (new)"), ("pretrained", "pretrained foundation model, zero-shot")]],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Every model on the same test data", fontsize=12)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.17, top=0.9)
    save(fig, "10_model_comparison.png")


def fig_confusion(P, Ptests):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    yt, ys = P[f"yt_{SEED}"], P[f"ys_{SEED}"]
    for r, name in enumerate([GPT, T5]):
        for c, (y, pr, names, ttl) in enumerate([(yt, P[f"pt_{name}_{SEED}"], FAULT_TYPES, "fault type"),
                                                 (ys, P[f"ps_{name}_{SEED}"], SENSOR_NAMES, "faulty sensor")]):
            ax = axes[r, c]
            cm = confusion_matrix(y, pr, labels=range(len(names)), normalize="true")
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            for a in range(len(names)):
                for b in range(len(names)):
                    if cm[a, b] >= 0.005:
                        ax.text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center", fontsize=8,
                                color="white" if cm[a, b] > 0.6 else "#222222")
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=40, ha="right")
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names)
            ax.set_xlabel("written by the model")
            ax.set_ylabel("truth")
            ax.set_title(f"{short(name)}: {ttl}")
    fig.suptitle(f"Confusion matrices of the generative models (test seed {SEED}, rows sum to 1)")
    fig.tight_layout()
    save(fig, "11_confusion_generative.png")


def fig_repair_heatmap(bench):
    rep = bench["repair_oracle"]
    names = [k for k in rep if k != "No repair"]
    n = len(names)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.1 * rows))
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        M = np.array([rep[name]["by_type_sensor"][f] for f in FAULT_TYPES[1:]])
        ax.imshow(M, cmap="Oranges", vmin=0, vmax=1.5, aspect="auto")
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if M[a, b] > 1.0 else "#222222")
        ax.set_xticks(range(len(SENSORS)))
        ax.set_xticklabels([s[:5] for s in SENSORS], fontsize=8)
        ax.set_yticks(range(len(FAULT_TYPES) - 1))
        ax.set_yticklabels(FAULT_TYPES[1:], fontsize=8)
        ax.set_title(f"{name}\nmedian {rep[name]['median_all']:.2f}", fontsize=8.5)
    fig.suptitle("Repair error (median NRMSE) for each fault x sensor, true labels given. Lighter = better; "
                 "colour capped at 1.5", fontsize=11)
    fig.tight_layout()
    save(fig, "12_repair_heatmap.png", dpi=110)


def fig_vs_length(P, bench, tests):
    X, yt, ys, clean = tests
    on = first_corrupted(X, clean, ys)
    f = yt != 0
    length = X.shape[1] - on
    bins = np.array([32, 64, 72, 80, 88, 96, 104, 112])     # every bin holds 140+ faulty windows
    centers = (bins[:-1] + bins[1:]) / 2
    models = [n for n in bench["detection"] if f"pt_{n}_{SEED}" in P and bench["detection"][n]["family"] != "baseline"]
    models += ["Gradient boosting + features", "Threshold rules (calibrated)"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=False)
    styles = {}
    for j, name in enumerate(models):
        fam = bench["detection"][name]["family"]
        col = {"baseline": "#9a9a9a", "discriminative": None, "generative": None}[fam]
        styles[name] = dict(color=col or SLOTS[j % 8], lw=2.4 if fam == "generative" else 1.3,
                            ls=("--" if "boosting" in name else ":") if fam == "baseline" else "-")
    for ax, ftype in zip(axes, ["all", "drift"]):
        for name in models:
            ok = (P[f"pt_{name}_{SEED}"] == yt) & (P[f"ps_{name}_{SEED}"] == ys)
            m = f if ftype == "all" else f & (yt == FAULT_TYPES.index("drift"))
            acc = [ok[m & (length >= a) & (length < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
            ax.plot(centers, acc, marker="o", ms=3, label=short(name), **styles[name])
        ax.set_xlabel("how many steps the fault has lasted by the end of the window")
        ax.set_ylabel("type and sensor both right")
        ax.set_title("all faults" if ftype == "all" else "drift only (the hardest fault)")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, ncol=2)
    fig.suptitle("Accuracy vs how long the fault has lasted by the end of the window "
                 f"(test seed {SEED}; first bin = onsets after step 64, mostly spikes)")
    fig.tight_layout()
    save(fig, "13_accuracy_vs_fault_length.png")


def fig_gallery(P, X, yt, ys, n=24, seed=7):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), n, replace=False))
    show = [(ST, "SensorT"), (GPT, "GPT"), (T5, "T5")]
    show = [(k, s) for k, s in show if f"pt_{k}_{SEED}" in P]
    fig, axes = plt.subplots(6, 4, figsize=(18, 17))
    for ax, i in zip(axes.flat, idx):
        plot_signal(ax, X[i], ys[i])
        ax.set_xticklabels([])
        ax.set_title(f"#{i}  truth: {label(yt[i], ys[i])}", fontsize=8.5, fontweight="bold")
        for j, (k, s) in enumerate(show):
            pt, ps = P[f"pt_{k}_{SEED}"][i], P[f"ps_{k}_{SEED}"][i]
            ok = pt == yt[i] and ps == ys[i]
            ax.text(0.0, -0.08 - 0.11 * j, f"{s:<8}{label(pt, ps)} {'✓' if ok else '✗'}", transform=ax.transAxes,
                    fontsize=7.5, family="monospace", color=GOOD if ok else BAD)
    fig.suptitle("24 random test windows and what three models answer (faulty sensor in red)", fontsize=12,
                 y=1.0)
    fig.tight_layout(h_pad=4.5, rect=(0, 0, 1, 0.98))
    save(fig, "14_inference_gallery.png", dpi=100)


def fig_errors(P, X, yt, ys, n=8):
    wrong = []
    for name in [GPT, T5]:
        pt, ps = P[f"pt_{name}_{SEED}"], P[f"ps_{name}_{SEED}"]
        w = np.where((pt != yt) | (ps != ys))[0]
        wrong += [(name, i) for i in w[:n // 2]]
    if not wrong:
        return
    fig, axes = plt.subplots(int(np.ceil(len(wrong) / 2)), 2, figsize=(14, 2.5 * np.ceil(len(wrong) / 2)))
    for ax, (name, i) in zip(np.atleast_1d(axes).flat, wrong):
        plot_signal(ax, X[i], ys[i])
        pt, ps = P[f"pt_{name}_{SEED}"][i], P[f"ps_{name}_{SEED}"][i]
        ax.set_title(f"{short(name)} wrote “{label(pt, ps)}”, truth is “{label(yt[i], ys[i])}”",
                     fontsize=9, color=BAD)
    for ax in np.atleast_1d(axes).flat[len(wrong):]:
        ax.axis("off")
    fig.suptitle("Where the generative models go wrong (first errors on the test set, not hand-picked)",
                 fontsize=11)
    fig.tight_layout()
    save(fig, "15_error_cases.png", dpi=110)


def fig_calibration(P, bench):
    yt = P[f"yt_{SEED}"]
    names = [n for n in [GPT, T5, ST, "FaultNet (1D-CNN)", "BERT-Tiny"] if f"conf_{n}_{SEED}" in P]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
    edges = np.array([0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001])
    for j, name in enumerate(names):
        conf = P[f"conf_{name}_{SEED}"]
        ok = P[f"pt_{name}_{SEED}"] == yt
        xs, ys_ = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (conf >= a) & (conf < b)
            if m.sum() >= 20:
                xs.append(conf[m].mean())
                ys_.append(ok[m].mean())
        ece = sum(abs(ok[(conf >= a) & (conf < b)].mean() - conf[(conf >= a) & (conf < b)].mean())
                  * ((conf >= a) & (conf < b)).mean() for a, b in zip(edges[:-1], edges[1:])
                  if ((conf >= a) & (conf < b)).any())
        ax.plot(xs, ys_, marker="o", ms=5, lw=2 if "Fault" in name and "Net" not in name else 1.3,
                color=SLOTS[j], label=f"{short(name)}  (ECE {100 * ece:.1f}%)")
    ax.set_xlabel("model's confidence in its fault-type answer")
    ax.set_ylabel("how often that answer is right")
    ax.set_title("Detection: confidence vs accuracy (on the dashed line = honest)")
    ax.set_xlim(0.3, 1.01)
    ax.set_ylim(0.3, 1.01)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    cal = bench.get("calibration", {})
    levels = [50, 80, 90, 95]
    w = 0.35
    for j, (name, c) in enumerate(cal.items()):
        ax.bar(np.arange(len(levels)) + (j - 0.5) * w, [100 * c[f"coverage_{l}"] for l in levels], width=w,
               color=SLOTS[j], label=short(name), edgecolor="white", linewidth=2)
    for k, l in enumerate(levels):
        ax.plot([k - 0.45, k + 0.45], [l, l], color="#222222", lw=1.5)
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"{l}% interval" for l in levels])
    ax.set_ylabel("% of true clean readings inside the interval")
    ax.set_title("Repair: do the predicted intervals cover the truth? (black line = target)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "16_calibration.png")


def main():
    global OUT
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--ckpt", default="checkpoints")
    p.add_argument("--out", default=OUT)
    p.add_argument("--n-test", type=int, default=5000)
    args = p.parse_args()
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(4)
    bench = json.load(open(os.path.join(args.results, "benchmark.json")))
    P = dict(np.load(os.path.join(args.results, "bench_predictions.npz")))
    models = {GPT: load_generative(os.path.join(args.ckpt, "generative_gpt.pt")),
              T5: load_generative(os.path.join(args.ckpt, "generative_t5.pt"))}
    hist = {GPT: json.load(open(os.path.join(args.ckpt, "history_generative_gpt.json"))),
            T5: json.load(open(os.path.join(args.ckpt, "history_generative_t5.json")))}
    tests = generate_dataset(args.n_test, seed=SEED, return_clean=True)
    X, yt, ys, clean = tests
    onset = first_corrupted(X, clean, ys)
    Xva, ytva, ysva = generate_dataset(4000, seed=1)

    print("Figures:")
    fig_learning(hist)
    fig_adaptation(GPT, hist[GPT], Xva, ytva, ysva, "5a_adaptation_gpt.png")
    fig_adaptation(T5, hist[T5], Xva, ytva, ysva, "5b_adaptation_t5.png")
    ex = [np.where(yt == 0)[0][0]] + [np.where((yt == k) & (ys == (k - 1) % 4 + 1))[0][0]
                                      for k in range(1, len(FAULT_TYPES))]
    fig_written_tokens(models, X, yt, ys, onset, ex)
    fig_repair_gallery(P, models, bench)
    fig_sampled(P, models)
    fig_attention(models, X, yt, ys, ex)
    fig_comparison(bench)
    fig_confusion(P, tests)
    fig_repair_heatmap(bench)
    fig_vs_length(P, bench, tests)
    fig_gallery(P, X, yt, ys)
    fig_errors(P, X, yt, ys)
    fig_calibration(P, bench)


if __name__ == "__main__":
    main()
