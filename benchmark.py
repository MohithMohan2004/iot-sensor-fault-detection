"""One benchmark for every model in the project: baselines, discriminative, generative,
and pretrained foundation models.

    python benchmark.py                 # everything (~30-40 min on a 4-core CPU)
    python benchmark.py --skip-chronos  # without the pretrained Chronos models

Detection is scored on three fresh 5,000-window test sets (seeds 12345 / 777 / 2024),
repair on 2,000 windows of seed 12345 (the same sets the README uses). It writes

    results/benchmark.json        every number
    results/summary.md            the summary tables
    results/bench_predictions.npz predictions and repaired columns, used by demo_generative.py
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import f1_score

from evaluate import load_model
from iot_fault.baselines import (ChronosRepair, RuleDetector, repair_simple, window_features)
from iot_fault.data import FAULT_TYPES, SENSORS, Normalizer, generate_dataset
from iot_fault.generative import (FaultGPT, detect_batch, first_corrupted, load_generative,
                                  repair_batch_gen)
from iot_fault.repair import repair_batch
from iot_fault.repair_net import load_repair_net, repair_batch_nn

SEEDS = [12345, 777, 2024]
DISCRIMINATIVE = [
    ("FaultNet (1D-CNN)", "checkpoints/faultnet.pt"),
    ("FaultTransformer (PatchTST-style)", "checkpoints/faultnet_transformer.pt"),
    ("SensorTransformer (axial)", "checkpoints/faultnet_sensor_transformer.pt"),
    ("Vanilla Transformer", "checkpoints/faultnet_vanilla.pt"),
    ("BERT-Tiny", "checkpoints/faultnet_bert.pt"),
    ("iTransformer", "checkpoints/faultnet_itransformer.pt"),
]
GENERATIVE = [
    ("FaultGPT (decoder-only)", "checkpoints/generative_gpt.pt"),
    ("FaultT5 (encoder-decoder)", "checkpoints/generative_t5.pt"),
    ("GPT-2 fine-tuned (pretrained, decoder-only)", "checkpoints/generative_gpt2.pt"),
    ("Chronos-T5 fine-tuned (pretrained, enc-dec)", "checkpoints/generative_chronos.pt"),
]
BEST_DISC = "SensorTransformer (axial)"


def det_metrics(yt, ys, pt, ps):
    tf, pf = yt != 0, pt != 0
    tp = (tf & pf).sum()
    return {
        "type_acc": float((pt == yt).mean()),
        "sensor_acc": float((ps == ys).mean()),
        "joint_acc": float(((pt == yt) & (ps == ys)).mean()),
        "type_macro_f1": float(f1_score(yt, pt, average="macro")),
        "det_recall": float(tp / max(tf.sum(), 1)),
        "det_precision": float(tp / max(pf.sum(), 1)),
        "false_alarm": float((pf & ~tf).sum() / max((~tf).sum(), 1)),
        "recall_by_type": {FAULT_TYPES[k]: float((pt[yt == k] == k).mean()) for k in range(len(FAULT_TYPES))},
    }


def nrmse(x, clean, sensor_idx):
    idx = np.arange(len(x))
    a, b = x[idx, :, sensor_idx], clean[idx, :, sensor_idx]
    return np.sqrt(((a - b) ** 2).mean(1)) / (b.std(1) + 1e-6)


def repair_metrics(fixed, X, clean, yt, ys):
    faulty = yt != 0
    sens = np.maximum(ys - 1, 0)
    before, after = nrmse(X, clean, sens), nrmse(fixed, clean, sens)
    out = {"median_all": float(np.median(after[faulty])), "mean_all": float(after[faulty].mean()),
           "improved": float((after[faulty] < before[faulty]).mean()),
           "by_type": {FAULT_TYPES[k]: float(np.median(after[yt == k])) for k in range(1, len(FAULT_TYPES))},
           "by_type_sensor": {FAULT_TYPES[k]: [float(np.median(after[(yt == k) & (sens == c)]))
                                               for c in range(len(SENSORS))]
                              for k in range(1, len(FAULT_TYPES))},
           "healthy_untouched": float(np.all(fixed[~faulty] == X[~faulty], axis=(1, 2)).mean())}
    return out, after


@torch.no_grad()
def predict_disc(model, norm, X, batch=500):
    lt, ls = [], []
    for s in range(0, len(X), batch):
        a, b = model(torch.from_numpy(norm(X[s:s + batch])))
        lt.append(a)
        ls.append(b)
    lt, ls = torch.cat(lt), torch.cat(ls)
    return lt.argmax(1).numpy(), ls.argmax(1).numpy(), lt.softmax(1).max(1).values.numpy()


def time_per_window(fn, X, reps=1):
    t = time.time()
    for _ in range(reps):
        fn(X)
    return 1000 * (time.time() - t) / (reps * len(X))


def features_cached(name, X, norm):
    path = f"checkpoints/bench_features_{name}.npy"
    if os.path.exists(path):
        F = np.load(path)
        if len(F) == len(X):
            return F
    t = time.time()
    F = window_features(X, norm.mean, norm.std)
    np.save(path, F)
    print(f"  features for {name}: {F.shape} in {time.time() - t:.0f}s", flush=True)
    return F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-test", type=int, default=5000)
    p.add_argument("--n-repair", type=int, default=2000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--skip-chronos", action="store_true")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    res = {"detection": {}, "repair_oracle": {}, "repair_e2e": {}, "meta": {}}
    save = {}

    # ------------------------------------------------------------ data
    print("Generating data...", flush=True)
    Xtr, yttr, ystr = generate_dataset(20000, seed=0)
    norm = Normalizer().fit(Xtr)
    tests = {s: generate_dataset(args.n_test, seed=s, return_clean=True) for s in SEEDS}
    for s in SEEDS:
        save[f"yt_{s}"], save[f"ys_{s}"] = tests[s][1], tests[s][2]

    def add_det(name, family, seed, pt, ps, extra=None):
        d = res["detection"].setdefault(name, {"family": family, "per_seed": {}})
        yt, ys = tests[seed][1], tests[seed][2]
        d["per_seed"][str(seed)] = det_metrics(yt, ys, pt, ps)
        if extra:
            d.update(extra)
        save[f"pt_{name}_{seed}"], save[f"ps_{name}_{seed}"] = pt, ps

    # ------------------------------------------------------------ trivial baselines
    for s in SEEDS:
        yt, ys = tests[s][1], tests[s][2]
        rng = np.random.default_rng(s)
        add_det("Random guess", "baseline", s, rng.integers(0, len(FAULT_TYPES), len(yt)),
                rng.integers(0, len(SENSORS) + 1, len(yt)), {"params": 0})
        add_det("Majority class (always 'normal')", "baseline", s, np.zeros_like(yt), np.zeros_like(ys),
                {"params": 0})

    # ------------------------------------------------------------ classical baselines
    print("Hand-crafted features (cached in checkpoints/)...", flush=True)
    Ftr = features_cached("train", Xtr, norm)
    Fte = {s: features_cached(f"test{s}", tests[s][0], norm) for s in SEEDS}
    rules = RuleDetector().calibrate(Ftr[yttr == 0], len(SENSORS))
    t = time.time()
    _ = window_features(tests[SEEDS[0]][0][:200], norm.mean, norm.std)
    feat_ms = 1000 * (time.time() - t) / 200
    for s in SEEDS:
        pt, ps = rules.predict_features(Fte[s], len(SENSORS))
        add_det("Threshold rules (calibrated)", "baseline", s, pt, ps, {"params": 0, "ms_per_window": feat_ms})

    print("Gradient-boosted trees on hand-crafted features...", flush=True)
    gb_t = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Ftr, yttr)
    gb_s = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Ftr, ystr)
    for s in SEEDS:
        add_det("Gradient boosting + features", "baseline", s, gb_t.predict(Fte[s]), gb_s.predict(Fte[s]),
                {"params": None, "ms_per_window": feat_ms})

    print("Isolation Forest (unsupervised, healthy windows only)...", flush=True)
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Ftr[yttr == 0])
    thr = np.quantile(-iso.score_samples(Ftr[yttr == 0]), 0.95)        # 5% false alarms on train
    for s in SEEDS:
        flag = (-iso.score_samples(Fte[s]) > thr).astype(np.int64)
        yt = tests[s][1]
        tf = yt != 0
        tp = (tf & (flag == 1)).sum()
        res["detection"].setdefault("Isolation Forest (unsupervised)", {"family": "baseline", "per_seed": {},
                                                                         "binary_only": True})
        res["detection"]["Isolation Forest (unsupervised)"]["per_seed"][str(s)] = {
            "det_recall": float(tp / tf.sum()), "det_precision": float(tp / max(flag.sum(), 1)),
            "false_alarm": float(((flag == 1) & ~tf).sum() / (~tf).sum())}

    # ------------------------------------------------------------ discriminative models
    X_time = tests[SEEDS[0]][0][:1000]
    for name, path in DISCRIMINATIVE:
        if not os.path.exists(path):
            print(f"  skip {name}: {path} missing")
            continue
        print(f"{name}...", flush=True)
        model, mnorm = load_model(path)
        n_params = sum(p.numel() for p in model.parameters())
        for s in SEEDS:
            pt, ps, conf = predict_disc(model, mnorm, tests[s][0])
            add_det(name, "discriminative", s, pt, ps)
            if s == SEEDS[0]:
                save[f"conf_{name}_{s}"] = conf
        ms = time_per_window(lambda X: predict_disc(model, mnorm, X), X_time)
        res["detection"][name].update({"params": n_params, "ms_per_window": ms})

    # ------------------------------------------------------------ generative models
    gen_models = {}
    for name, path in GENERATIVE:
        if not os.path.exists(path):
            print(f"  skip {name}: {path} missing")
            continue
        print(f"{name}...", flush=True)
        model = load_generative(path)
        gen_models[name] = model
        n_params = sum(p.numel() for p in model.parameters())
        extra = {"params": n_params}
        for s in SEEDS:
            X, yt, ys, clean = tests[s]
            pt, ps, po = detect_batch(model, X)
            add_det(name, "generative", s, pt, ps)
            with torch.no_grad():
                conf = np.concatenate([model(torch.from_numpy(X[i:i + 500]))[0].softmax(1).max(1).values.numpy()
                                       for i in range(0, len(X), 500)])
            if s == SEEDS[0]:
                save[f"conf_{name}_{s}"] = conf
            if po is not None:
                on = first_corrupted(X, clean, ys)
                f = ys > 0
                res["detection"][name]["per_seed"][str(s)]["onset_within_4"] = float(
                    (np.abs(po[f] - on[f]) <= 4).mean())
                res["detection"][name]["per_seed"][str(s)]["onset_mae"] = float(np.abs(po[f] - on[f]).mean())
                save[f"po_{name}_{s}"] = po
        extra["ms_per_window"] = time_per_window(lambda X: detect_batch(model, X), X_time)
        res["detection"][name].update(extra)

    for d in res["detection"].values():                      # mean / std over seeds
        keys = [k for k, v in next(iter(d["per_seed"].values())).items() if isinstance(v, float)]
        d["mean"] = {k: float(np.mean([d["per_seed"][str(s)][k] for s in SEEDS])) for k in keys}
        d["std"] = {k: float(np.std([d["per_seed"][str(s)][k] for s in SEEDS])) for k in keys}

    # ------------------------------------------------------------ repair
    print("Repair...", flush=True)
    s = SEEDS[0]
    X, yt, ys, clean = (a[:args.n_repair] for a in tests[s])
    on = first_corrupted(X, clean, ys)
    sens = np.maximum(ys - 1, 0)
    save.update({"rep_X": X, "rep_clean": clean, "rep_yt": yt, "rep_ys": ys, "rep_onset": on})

    def add_rep(table, name, family, fixed, needs=None, sec=None):
        m, after = repair_metrics(fixed, X, clean, yt, ys)
        m["family"] = family
        if needs:
            m["needs"] = needs
        if sec is not None:
            m["sec_per_window"] = sec
        res[table][name] = m
        save[f"{table}_{name}"] = fixed[np.arange(len(X)), :, sens]
        print(f"  {table:<14} {name:<38} median NRMSE {m['median_all']:.3f}  "
              + "  ".join(f"{k} {v:.2f}" for k, v in m["by_type"].items()), flush=True)

    nf = max(int((yt != 0).sum()), 1)

    def timed(fn):
        t = time.time()
        out = fn()
        return out, (time.time() - t) / nf

    # oracle: true type, sensor and onset
    add_rep("repair_oracle", "No repair", "baseline", X.copy())
    for meth, label in [("hold_last", "Hold last value (LOCF)"), ("median_filter", "Rolling median filter")]:
        fixed, sec = timed(lambda: repair_simple(X, yt, ys, on, meth))
        add_rep("repair_oracle", label, "baseline", fixed, "type, sensor, onset", sec)
    fixed, sec = timed(lambda: repair_batch(X, yt, ys))
    add_rep("repair_oracle", "Rule-based model fitting (repair.py)", "existing", fixed, "type, sensor", sec)
    rnet = load_repair_net("checkpoints/repairnet.pt")
    fixed, sec = timed(lambda: repair_batch_nn(rnet, X, yt, ys))
    add_rep("repair_oracle", "RepairNet (transformer regressor)", "existing", fixed, "type, sensor", sec)
    for name, model in gen_models.items():
        fixed, sec = timed(lambda: repair_batch_gen(model, X, yt, ys, on))
        needs = "type, sensor, onset" if isinstance(model, FaultGPT) else "type, sensor"
        add_rep("repair_oracle", name, "generative", fixed, needs, sec)

    if not args.skip_chronos:
        for mid, label, cov in [("amazon/chronos-2", "Chronos-2 zero-shot (+ other sensors)", True),
                                ("amazon/chronos-bolt-small", "Chronos-Bolt-small zero-shot (univariate)", False)]:
            try:
                cr = ChronosRepair(mid, covariates=cov)
                n_params = sum(p.numel() for p in cr.pipe.model.parameters())
                fixed, sec = timed(lambda: cr.repair(X, yt, ys, on))
                add_rep("repair_oracle", label, "pretrained", fixed, "type, sensor, onset", sec)
                res["repair_oracle"][label]["params"] = n_params
            except Exception as e:                        # no network, etc.
                print(f"  skip {label}: {e}")
            torch.set_grad_enabled(True)

    # end to end: each repair driven by a detector's own predictions
    pt_b, ps_b = save[f"pt_{BEST_DISC}_{s}"][:args.n_repair], save[f"ps_{BEST_DISC}_{s}"][:args.n_repair]
    add_rep("repair_e2e", "No repair", "baseline", X.copy())
    fixed, sec = timed(lambda: repair_batch(X, pt_b, ps_b))
    add_rep("repair_e2e", "SensorTransformer -> rule-based repair", "existing", fixed, None, sec)
    fixed, sec = timed(lambda: repair_batch_nn(rnet, X, pt_b, ps_b))
    add_rep("repair_e2e", "SensorTransformer -> RepairNet", "existing", fixed, None, sec)
    for name, model in gen_models.items():
        pt, ps, po = detect_batch(model, X)
        fixed, sec = timed(lambda: repair_batch_gen(model, X, pt, ps, po))
        add_rep("repair_e2e", f"{name} (detects + repairs)", "generative", fixed, None, sec)

    # probabilistic repair: does the predicted spread cover the truth?
    res["calibration"] = {}
    f = np.where(yt != 0)[0]
    for name, model in gen_models.items():
        xs = torch.from_numpy(X[f])
        ft, sv = torch.from_numpy(yt[f]).long(), torch.from_numpy(ys[f] - 1).long()
        with torch.no_grad():
            if isinstance(model, FaultGPT):
                st = torch.from_numpy(np.maximum(on[f] - 4, 16)).long()
                col, sig = model.generate_repair(xs, ft, sv, st)
            else:
                col, sig, _ = model.generate_repair(xs, ft, sv)
        col, sig = col.numpy(), sig.numpy()
        truth = clean[f, :, ys[f] - 1]
        T = X.shape[1]
        after = np.arange(T)[None] >= on[f][:, None]
        err = np.abs(truth - col)[after]
        sg = sig[after]
        res["calibration"][name] = {f"coverage_{int(q * 100)}": float((err <= z * sg + 1e-9).mean())
                                    for q, z in [(0.5, 0.674), (0.8, 1.282), (0.9, 1.645), (0.95, 1.960)]}
        print(f"  {name} interval coverage: {res['calibration'][name]}")

    res["meta"] = {"seeds": SEEDS, "n_test": args.n_test, "n_repair": args.n_repair, "threads": args.threads,
                   "fault_types": FAULT_TYPES, "sensors": SENSORS}
    with open(os.path.join(args.out, "benchmark.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    np.savez_compressed(os.path.join(args.out, "bench_predictions.npz"), **save)
    write_summary(res, os.path.join(args.out, "summary.md"))
    print(open(os.path.join(args.out, "summary.md")).read())


def _pct(m, sd=None):
    if m is None:
        return "—"
    return f"{100 * m:.1f}" + (f" ± {100 * sd:.1f}" if sd is not None else "")


def write_summary(res, path):
    L = ["# Benchmark summary", "",
         "Detection: mean ± std over three 5,000-window test sets (seeds 12345 / 777 / 2024). "
         "Repair: median NRMSE on the faulty sensor over 2,000 windows of seed 12345 "
         "(0 = perfect, ~1 = no better than ignoring the signal). CPU timings with 4 threads.", "",
         "## Fault detection", "",
         "| Family | Model | Params | Fault type acc % | Faulty sensor acc % | Both right % | Type macro-F1 % "
         "| Fault recall % | False alarms % | ms / window |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = {"baseline": 0, "discriminative": 1, "generative": 2}
    for name, d in sorted(res["detection"].items(), key=lambda kv: order[kv[1]["family"]]):
        m, sd = d["mean"], d["std"]
        params = d.get("params")
        ptxt = "—" if params is None else (f"{params / 1e3:.0f}k" if params else "0")
        ms = d.get("ms_per_window")
        L.append(f"| {d['family']} | {name} | {ptxt} | {_pct(m.get('type_acc'), sd.get('type_acc'))} | "
                 f"{_pct(m.get('sensor_acc'), sd.get('sensor_acc'))} | {_pct(m.get('joint_acc'))} | "
                 f"{_pct(m.get('type_macro_f1'))} | {_pct(m.get('det_recall'))} | {_pct(m.get('false_alarm'))} | "
                 f"{'—' if ms is None else f'{ms:.2f}'} |")
    L += ["", "## Recall per fault type (seed 12345)", "",
          "| Model | " + " | ".join(FAULT_TYPES) + " |", "|---|" + "---:|" * len(FAULT_TYPES)]
    for name, d in sorted(res["detection"].items(), key=lambda kv: order[kv[1]["family"]]):
        r = d["per_seed"]["12345"].get("recall_by_type")
        if r:
            L.append(f"| {name} | " + " | ".join(f"{100 * r[k]:.1f}" for k in FAULT_TYPES) + " |")

    for table, title in [("repair_oracle", "Repair given the true labels (and onset where a method needs it)"),
                         ("repair_e2e", "Repair end to end (each method driven by a detector's predictions)")]:
        L += ["", f"## {title}", "",
              "| Family | Method | Needs | " + " | ".join(FAULT_TYPES[1:]) + " | All (median) | Improved % "
              "| Healthy untouched % | ms / faulty window |",
              "|---|---|---|" + "---:|" * (len(FAULT_TYPES) - 1) + "---:|---:|---:|---:|"]
        for name, m in res[table].items():
            sec = m.get("sec_per_window")
            L.append(f"| {m['family']} | {name} | {m.get('needs', '—')} | "
                     + " | ".join(f"{m['by_type'][k]:.2f}" for k in FAULT_TYPES[1:])
                     + f" | **{m['median_all']:.2f}** | {100 * m['improved']:.0f} | "
                     f"{100 * m['healthy_untouched']:.0f} | {'—' if sec is None else f'{1000 * sec:.1f}'} |")
    if res.get("calibration"):
        L += ["", "## Generative repair: predicted uncertainty vs truth (faulty part, true labels)", "",
              "| Model | 50% interval | 80% | 90% | 95% |", "|---|---:|---:|---:|---:|"]
        for name, c in res["calibration"].items():
            L.append(f"| {name} | " + " | ".join(f"{100 * c[k]:.0f}%" for k in
                                                  ["coverage_50", "coverage_80", "coverage_90", "coverage_95"]) + " |")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
