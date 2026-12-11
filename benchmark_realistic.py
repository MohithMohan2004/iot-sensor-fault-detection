"""How do the models behave on realistic data, and what do they reach when trained on it?

    python benchmark_realistic.py --mode zeroshot   # models trained on synthetic data, used unchanged
    python benchmark_realistic.py --mode trained    # the same models trained on the realistic 70 %
    (add --skip-chronos to leave out zero-shot Chronos-2 repair)

Data: data/realistic_10k.npz from iot_fault/realistic.py (four kinds of site, 1-15 min
sampling, weather, schedules, thermostats, defrost cycles, altitude, sensor quantisation and
lag, legitimate events, varied faults), split 70 / 30 and stratified by fault type
(load_realistic). Both modes are scored on the same 30 % test part (3,001 windows), which no
model is trained or selected on.

  zeroshot  checkpoints/ (trained on synthetic data); baselines fitted on synthetic data;
            compared with the synthetic-test numbers in results/benchmark.json
            -> results/realistic_zeroshot_{benchmark.json,summary.md},
               demo/17_realistic_data.png, 18_realistic_vs_synthetic.png, 19_realistic_breakdown.png
  trained   checkpoints_realistic/ (train.py / train_repair.py / train_generative.py with
            --data realistic); baselines fitted on the realistic 70 %; compared with zeroshot
            -> results/realistic_trained_{benchmark.json,summary.md},
               demo/20_realistic_trained_vs_zeroshot.png, 21_realistic_trained_breakdown.png
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from benchmark import (BEST_DISC, DISCRIMINATIVE, GENERATIVE, det_metrics, features_cached,
                       predict_disc, repair_metrics)
from evaluate import load_model
from iot_fault.baselines import ChronosRepair, RuleDetector, repair_simple, window_features
from iot_fault.data import FAULT_TYPES, SENSORS, Normalizer, generate_dataset
from iot_fault.generative import FaultGPT, detect_batch, load_generative, repair_batch_gen
from iot_fault.realistic import REAL_DATA, REAL_SPLIT, SITES, SUBTYPES, load_realistic
from iot_fault.repair import repair_batch
from iot_fault.repair_net import load_repair_net, repair_batch_nn

MODES = {
    "zeroshot": dict(ckpt="checkpoints", ref_file="benchmark.json", ref_label="synthetic test"),
    "trained": dict(ckpt="checkpoints_realistic", ref_file="realistic_zeroshot_benchmark.json",
                    ref_label="zero-shot (trained on synthetic)"),
}


def _in(ckpt_dir, path):
    return os.path.join(ckpt_dir, os.path.basename(path))


def breakdown(d, pt, ps):
    """Accuracy per site / interval / fault subtype / fault length, false alarms per event."""
    yt, ys = d["y_type"], d["y_sensor"]
    ok = (pt == yt) & (ps == ys)
    healthy = yt == 0
    out = {"by_site": {s: float(ok[d["site"] == s].mean()) for s in SITES},
           "by_interval": {str(i): float(ok[d["interval"] == i].mean()) for i in np.unique(d["interval"])},
           "by_subtype": {}, "false_alarm_by_event": {}, "by_fault_length": {}}
    for f, subs in SUBTYPES.items():
        for sub in subs:
            m = (yt == FAULT_TYPES.index(f)) & (d["subtype"] == sub)
            if m.any():
                out["by_subtype"][f"{f}/{sub}"] = float(ok[m].mean())
    for ev in np.unique(d["event"][healthy]):
        m = healthy & (d["event"] == ev)
        out["false_alarm_by_event"][str(ev)] = float((pt[m] != 0).mean())
    length = 128 - d["onset"]
    for lo, hi, lab in [(16, 40, "16-39 steps"), (40, 80, "40-79"), (80, 113, "80-112")]:
        m = ~healthy & (length >= lo) & (length < hi)
        out["by_fault_length"][lab] = float(ok[m].mean())
    out["detected_any_fault"] = float((pt[~healthy] != 0).mean())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--skip-chronos", action="store_true")
    p.add_argument("--out", default="results")
    p.add_argument("--mode", choices=list(MODES), default="zeroshot")
    args = p.parse_args()
    cfg = MODES[args.mode]
    ckpt = cfg["ckpt"]
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    d = load_realistic("test")
    X, clean, yt, ys, on = d["X"], d["clean"], d["y_type"], d["y_sensor"], d["onset"]
    res = {"detection": {}, "repair_oracle": {}, "repair_e2e": {},
           "meta": {"n": int(len(X)), "n_faulty": int((yt != 0).sum()), "data": REAL_DATA,
                    "split": "30 % test part", "mode": args.mode, "checkpoints": ckpt,
                    "ref_label": cfg["ref_label"]}}
    ref_path = os.path.join(args.out, cfg["ref_file"])
    syn = json.load(open(ref_path)) if os.path.exists(ref_path) else None
    preds = {}

    def add_det(name, family, pt, ps, ms=None):
        m = det_metrics(yt, ys, pt, ps)
        m.update(breakdown(d, pt, ps))
        m["family"] = family
        if ms is not None:
            m["ms_per_window"] = ms
        if syn and name in syn["detection"]:
            r = syn["detection"][name]
            r = r.get("mean", r)                                  # benchmark.json keeps seed means
            m["ref"] = {k: r.get(k) for k in ["type_acc", "sensor_acc", "joint_acc", "false_alarm"]}
        res["detection"][name] = m
        preds[name] = (pt, ps)
        print(f"  {name:<46} type {m['type_acc']:.3f}  sensor {m['sensor_acc']:.3f}  both {m['joint_acc']:.3f}"
              f"  false alarms {m['false_alarm']:.3f}", flush=True)

    # ------------------------------------------------------------ baselines
    print("Baselines...", flush=True)
    if args.mode == "zeroshot":
        Xtr, yttr, ystr = generate_dataset(20000, seed=0)
        norm = Normalizer().fit(Xtr)
        Ftr = features_cached("train", Xtr, norm)
        Fre = features_cached("realistic_test_synnorm", X, norm)
    else:
        tr = load_realistic("train_full")
        Xtr, yttr, ystr = tr["X"], tr["y_type"], tr["y_sensor"]
        norm = Normalizer().fit(Xtr)
        Ftr = features_cached("realistic_train_realnorm", Xtr, norm)
        Fre = features_cached("realistic_test_realnorm", X, norm)
    rules = RuleDetector().calibrate(Ftr[yttr == 0], len(SENSORS))
    add_det("Threshold rules (calibrated)", "baseline", *rules.predict_features(Fre, len(SENSORS)))
    gb_cfg = dict(max_iter=300)
    if args.mode == "trained":
        # tune the gradient boosting like the neural models: fit on the train part, pick the
        # settings with the best validation accuracy, never look at the 30 % test part
        sp = np.load(REAL_SPLIT)
        is_val = np.isin(np.sort(np.concatenate([sp["train"], sp["val"]])), sp["val"])
        grid = [dict(max_iter=300),
                dict(max_iter=600, learning_rate=0.05),
                dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0),
                dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40),
                dict(max_iter=800, learning_rate=0.03, max_depth=8, l2_regularization=0.5)]
        best = -1
        for g in grid:
            a = HistGradientBoostingClassifier(random_state=0, **g).fit(Ftr[~is_val], yttr[~is_val])
            b = HistGradientBoostingClassifier(random_state=0, **g).fit(Ftr[~is_val], ystr[~is_val])
            sc = (a.predict(Ftr[is_val]) == yttr[is_val]).mean() + (b.predict(Ftr[is_val]) == ystr[is_val]).mean()
            print(f"  GBDT {g}: val type+sensor {sc:.4f}", flush=True)
            if sc > best:
                best, gb_cfg = sc, g
        Ftr, yttr, ystr = Ftr[~is_val], yttr[~is_val], ystr[~is_val]
        res["gbdt_config"] = gb_cfg
    gb_t = HistGradientBoostingClassifier(random_state=0, **gb_cfg).fit(Ftr, yttr)
    gb_s = HistGradientBoostingClassifier(random_state=0, **gb_cfg).fit(Ftr, ystr)
    add_det("Gradient boosting + features", "baseline", gb_t.predict(Fre), gb_s.predict(Fre))

    # ------------------------------------------------------------ neural detectors
    print("Discriminative models...", flush=True)
    for name, path in DISCRIMINATIVE:
        path = _in(ckpt, path)
        if not os.path.exists(path):
            print(f"  skip {name}: {path} missing")
            continue
        model, mnorm = load_model(path)
        t = time.time()
        pt, ps, _ = predict_disc(model, mnorm, X)
        add_det(name, "discriminative", pt, ps, 1000 * (time.time() - t) / len(X))

    print("Generative models...", flush=True)
    gen = {}
    for name, path in GENERATIVE:
        path = _in(ckpt, path)
        if not os.path.exists(path):
            print(f"  skip {name}: {path} missing")
            continue
        model = load_generative(path)
        gen[name] = model
        t = time.time()
        pt, ps, po = detect_batch(model, X)
        family = "pretrained fine-tuned" if "pretrained" in name else "generative"
        add_det(name, family, pt, ps, 1000 * (time.time() - t) / len(X))
        if po is not None:
            f = yt != 0
            res["detection"][name]["onset_within_4"] = float((np.abs(po[f] - on[f]) <= 4).mean())
        preds[name] = (pt, ps, po)

    # ------------------------------------------------------------ repair
    print("Repair (true labels)...", flush=True)
    nf = int((yt != 0).sum())

    def add_rep(table, name, family, fn, needs=None):
        t = time.time()
        fixed = fn()
        sec = (time.time() - t) / nf
        m, after = repair_metrics(fixed, X, clean, yt, ys)
        m.update({"family": family, "sec_per_window": sec})
        if needs:
            m["needs"] = needs
        f = yt != 0
        m["by_site"] = {s: float(np.median(after[f & (d["site"] == s)])) for s in SITES}
        m["by_subtype"] = {f"{ft}/{sub}": float(np.median(after[(yt == FAULT_TYPES.index(ft)) & (d["subtype"] == sub)]))
                           for ft, subs in SUBTYPES.items() for sub in subs
                           if ((yt == FAULT_TYPES.index(ft)) & (d["subtype"] == sub)).any()}
        if syn and name in syn.get(table, {}):
            m["ref_median"] = syn[table][name]["median_all"]
        res[table][name] = m
        print(f"  {table:<14} {name:<46} median NRMSE {m['median_all']:.3f}  improved {m['improved']:.2f}", flush=True)

    add_rep("repair_oracle", "No repair", "baseline", lambda: X.copy())
    add_rep("repair_oracle", "Hold last value (LOCF)", "baseline",
            lambda: repair_simple(X, yt, ys, on, "hold_last"), "type, sensor, onset")
    add_rep("repair_oracle", "Rolling median filter", "baseline",
            lambda: repair_simple(X, yt, ys, on, "median_filter"), "type, sensor, onset")
    add_rep("repair_oracle", "Rule-based model fitting (repair.py)", "existing",
            lambda: repair_batch(X, yt, ys), "type, sensor")
    rnet = load_repair_net(_in(ckpt, "checkpoints/repairnet.pt"))
    add_rep("repair_oracle", "RepairNet (transformer regressor)", "existing",
            lambda: repair_batch_nn(rnet, X, yt, ys), "type, sensor")
    for name, model in gen.items():
        needs = "type, sensor, onset" if isinstance(model, FaultGPT) else "type, sensor"
        add_rep("repair_oracle", name, res["detection"][name]["family"],
                lambda: repair_batch_gen(model, X, yt, ys, on), needs)
    if not args.skip_chronos:
        try:
            cr = ChronosRepair("amazon/chronos-2", covariates=True)
            add_rep("repair_oracle", "Chronos-2 zero-shot (+ other sensors)", "pretrained",
                    lambda: cr.repair(X, yt, ys, on), "type, sensor, onset")
        except Exception as e:
            print(f"  skip Chronos-2: {e}")
        torch.set_grad_enabled(True)

    print("Repair (end to end)...", flush=True)
    pb, sb = preds[BEST_DISC][:2]
    add_rep("repair_e2e", "No repair", "baseline", lambda: X.copy())
    add_rep("repair_e2e", "SensorTransformer -> rule-based repair", "existing", lambda: repair_batch(X, pb, sb))
    add_rep("repair_e2e", "SensorTransformer -> RepairNet", "existing", lambda: repair_batch_nn(rnet, X, pb, sb))
    for name, model in gen.items():
        pt, ps, po = preds[name]
        add_rep("repair_e2e", f"{name} (detects + repairs)", res["detection"][name]["family"],
                lambda: repair_batch_gen(model, X, pt, ps, po))

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"realistic_{args.mode}")
    with open(stem + "_benchmark.json", "w") as fh:
        json.dump(res, fh, indent=1)
    write_summary(res, stem + "_summary.md")
    figures(d, res, args.mode)
    print(f"Wrote {stem}_benchmark.json, {stem}_summary.md and figures in demo/")


# --------------------------------------------------------------------------- report
def _p(v):
    return "—" if v is None else f"{100 * v:.1f}"


def write_summary(res, path):
    m = res["meta"]
    ref = m["ref_label"]
    who = ("Every model is the one trained on the synthetic data, used unchanged (zero-shot)."
           if m["mode"] == "zeroshot" else
           "Every model is trained on the realistic 70 % (validation carved out of it), from "
           f"`{m['checkpoints']}/`. Rule-based repair and Chronos-2 have nothing to train.")
    L = [f"# Realistic data benchmark: {'zero-shot' if m['mode'] == 'zeroshot' else 'trained on realistic data'}", "",
         f"Test set: the {m['split']} of `{m['data']}`: {m['n']:,} windows, {m['n_faulty']:,} faulty, never used "
         f"for training or model selection. {who} Arrows show *{ref}* → *this run*.", "",
         "## Fault detection", "",
         "| Family | Model | Type acc % | Sensor acc % | Both right % | False alarms % | Any fault flagged % | ms / window |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]

    def arrow(r, k):
        a = (r.get("ref") or {}).get(k)
        return (f"{_p(a)} → " if a is not None else "") + f"**{_p(r[k])}**"
    for name, r in res["detection"].items():
        ms = r.get("ms_per_window")
        L.append(f"| {r['family']} | {name} | {arrow(r, 'type_acc')} | {arrow(r, 'sensor_acc')} | "
                 f"{arrow(r, 'joint_acc')} | {arrow(r, 'false_alarm')} | {_p(r['detected_any_fault'])} | "
                 f"{'—' if ms is None else f'{ms:.2f}'} |")
    names = list(res["detection"])
    for key, title, lab in [("recall_by_type", "Recall per fault type", FAULT_TYPES),
                            ("by_site", "Both right % per site", SITES),
                            ("by_fault_length", "Both right % on faulty windows, by how long the fault lasts",
                             ["16-39 steps", "40-79", "80-112"])]:
        L += ["", f"## {title}", "", "| Model | " + " | ".join(lab) + " |", "|---|" + "---:|" * len(lab)]
        for n in names:
            L.append(f"| {n} | " + " | ".join(_p(res["detection"][n][key].get(k)) for k in lab) + " |")
    subs = list(next(iter(res["detection"].values()))["by_subtype"])
    L += ["", "## Both right % per fault subtype", "", "| Model | " + " | ".join(subs) + " |",
          "|---|" + "---:|" * len(subs)]
    for n in names:
        L.append(f"| {n} | " + " | ".join(_p(res["detection"][n]["by_subtype"].get(k)) for k in subs) + " |")
    evs = list(next(iter(res["detection"].values()))["false_alarm_by_event"])
    L += ["", "## False alarms % on healthy windows, by legitimate event", "",
          "| Model | " + " | ".join(evs) + " |", "|---|" + "---:|" * len(evs)]
    for n in names:
        L.append(f"| {n} | " + " | ".join(_p(res["detection"][n]["false_alarm_by_event"].get(k)) for k in evs) + " |")
    for table, title in [("repair_oracle", "Repair given the true labels (median NRMSE, 0 = perfect)"),
                         ("repair_e2e", "Repair end to end (each method driven by a detector's predictions)")]:
        L += ["", f"## {title}", "",
              "| Family | Method | " + " | ".join(FAULT_TYPES[1:]) + f" | All: {ref} → this run | Improved % |",
              "|---|---|" + "---:|" * (len(FAULT_TYPES) - 1) + "---:|---:|"]
        for name, r in res[table].items():
            sm = r.get("ref_median")
            L.append(f"| {r['family']} | {name} | " + " | ".join(f"{r['by_type'][k]:.2f}" for k in FAULT_TYPES[1:])
                     + f" | {'—' if sm is None else f'{sm:.2f} →'} **{r['median_all']:.2f}** | {100 * r['improved']:.0f} |")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def _bars(res, ref_label, this_label, path):
    det = {n: r for n, r in res["detection"].items() if r.get("ref")}
    rep = {n: r for n, r in res["repair_oracle"].items() if r.get("ref_median") is not None}
    fig, ax = plt.subplots(1, 2, figsize=(17, 0.38 * max(len(det), len(rep)) + 2.5))
    for a, items, get_ref, get_this, xlabel, title in [
            (ax[0], det, lambda r: 100 * r["ref"]["joint_acc"], lambda r: 100 * r["joint_acc"],
             "fault type and sensor both right (%)", "Detection (higher is better)"),
            (ax[1], rep, lambda r: r["ref_median"], lambda r: r["median_all"],
             "median repair NRMSE, true labels", "Repair (lower is better)")]:
        names = list(items)
        y = np.arange(len(names))
        a.barh(y - 0.2, [get_ref(items[n]) for n in names], 0.4, label=ref_label, color="#9db4d0")
        a.barh(y + 0.2, [get_this(items[n]) for n in names], 0.4, label=this_label, color="#d9534f")
        a.set_yticks(y, names, fontsize=8)
        a.invert_yaxis()
        a.set_xlabel(xlabel)
        a.legend(fontsize=8)
        a.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _heatmap(res, title, path):
    names = list(res["detection"])
    first = res["detection"][names[0]]
    cols = [("site", k) for k in SITES] + [("subtype", k) for k in first["by_subtype"]] \
        + [("fa", k) for k in first["false_alarm_by_event"]]
    M = np.array([[res["detection"][n]["by_site"][k] if g == "site" else
                   res["detection"][n]["by_subtype"][k] if g == "subtype" else
                   1 - res["detection"][n]["false_alarm_by_event"][k] for g, k in cols] for n in names])
    fig, ax = plt.subplots(figsize=(22, 0.45 * len(names) + 3))
    im = ax.imshow(100 * M, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xticks(range(len(cols)), [("site: " if g == "site" else "no false alarm: " if g == "fa" else "") + k
                                     for g, k in cols], rotation=60, ha="right", fontsize=8)
    for i in range(len(names)):
        for j in range(len(cols)):
            ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.02, label="% right")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figures(d, res, mode):
    os.makedirs("demo", exist_ok=True)
    if mode == "trained":
        _bars(res, "zero-shot (trained on synthetic)", "trained on realistic 70 %",
              "demo/20_realistic_trained_vs_zeroshot.png")
        _heatmap(res, "Trained on realistic data, scored on the 30 % test part: % both right per site and fault "
                      "subtype; % healthy windows not flagged per legitimate event",
                 "demo/21_realistic_trained_breakdown.png")
        return
    fig, ax = plt.subplots(4, 4, figsize=(18, 11))
    rng = np.random.default_rng(0)
    for r, site in enumerate(SITES):
        for c in range(4):
            idx = np.where((d["site"] == site) & (d["y_sensor"] == c + 1))[0]
            j = rng.choice(idx)
            a = ax[r, c]
            a.plot(d["clean"][j, :, c], color="tab:green", lw=1.2, label="true signal")
            a.plot(d["X"][j, :, c], color="tab:red", lw=0.8, alpha=0.85, label="measured")
            a.axvline(d["onset"][j], color="k", ls=":", lw=1)
            a.set_title(f"{site}, {SENSORS[c]}: {FAULT_TYPES[d['y_type'][j]]} / {d['subtype'][j]}\n"
                        f"every {d['interval'][j]} min, event: {d['event'][j]}", fontsize=8)
            a.tick_params(labelsize=7)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Realistic data: one random faulty test window per site and sensor (dotted: fault onset)")
    fig.tight_layout()
    fig.savefig("demo/17_realistic_data.png", dpi=110)
    plt.close(fig)
    _bars(res, "synthetic test", "realistic (zero-shot)", "demo/18_realistic_vs_synthetic.png")
    _heatmap(res, "Zero-shot on realistic data: % both right per site and fault subtype; "
                  "% healthy windows not flagged per legitimate event", "demo/19_realistic_breakdown.png")


if __name__ == "__main__":
    main()
