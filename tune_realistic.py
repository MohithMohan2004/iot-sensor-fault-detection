"""Hyperparameter search for every model on the fixed realistic dataset.

    python tune_realistic.py --slots 4 --threads 2

Data never changes: data/realistic_10k.npz with the fixed 70 / 30 split in
data/realistic_split.npz. Each trial trains on the train part (85 % of the 70 %) and is
scored on the validation part (the other 15 %); the 30 % test part is not touched here.
benchmark_realistic.py --mode trained scores the winners on it afterwards.

Trial 0 of every model is its current default recipe, so tuning can only keep or beat
it on validation. The other trials are drawn from a per-model search space with a fixed
seed. Each trial writes to checkpoints_realistic/tuning/<model>_t<k>/; the best one per
model is copied to checkpoints_realistic/ under the usual file name. Rerunning skips
trials that already finished.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PY = sys.executable
ROOT = "checkpoints_realistic"
TUNE = os.path.join(ROOT, "tuning")

# model -> (script, arch, checkpoint file, history file, kind)
MODELS = {
    "gpt2":               ("train_generative.py", "gpt2", "generative_gpt2.pt", "history_generative_gpt2.json", "gen"),
    "chronos":            ("train_generative.py", "chronos", "generative_chronos.pt", "history_generative_chronos.json", "gen"),
    "gpt":                ("train_generative.py", "gpt", "generative_gpt.pt", "history_generative_gpt.json", "gen"),
    "t5":                 ("train_generative.py", "t5", "generative_t5.pt", "history_generative_t5.json", "gen"),
    "vanilla":            ("train.py", "vanilla", "faultnet_vanilla.pt", "history_vanilla.json", "disc"),
    "bert":               ("train.py", "bert", "faultnet_bert.pt", "history_bert.json", "disc"),
    "itransformer":       ("train.py", "itransformer", "faultnet_itransformer.pt", "history_itransformer.json", "disc"),
    "sensor_transformer": ("train.py", "sensor_transformer", "faultnet_sensor_transformer.pt",
                           "history_sensor_transformer.json", "disc"),
    "transformer":        ("train.py", "transformer", "faultnet_transformer.pt", "history_transformer.json", "disc"),
    "cnn":                ("train.py", "cnn", "faultnet.pt", "history.json", "disc"),
    "repairnet":          ("train_repair.py", None, "repairnet.pt", "history_repair.json", "repair"),
}

# (number of trials, search space). Keys starting with "cfg_" are model constructor settings.
SPACES = {
    "cnn": (8, dict(epochs=[30, 50], lr=[1e-3, 2e-3, 4e-3], weight_decay=[1e-4, 1e-3, 1e-2],
                    label_smoothing=[0.0, 0.05, 0.1], batch_size=[64, 128],
                    cfg_hidden=[64, 96, 128], cfg_dropout=[0.1, 0.3, 0.5])),
    "transformer": (8, dict(epochs=[30, 40], lr=[5e-4, 1e-3, 2e-3], weight_decay=[1e-4, 1e-2, 0.05],
                            label_smoothing=[0.0, 0.05, 0.1], batch_size=[64, 128], clip=[1.0],
                            cfg_d_model=[64, 96], cfg_n_layers=[2, 3, 4], cfg_dropout=[0.1, 0.2],
                            cfg_head_dropout=[0.2, 0.4])),
    "sensor_transformer": (8, dict(epochs=[30, 45], lr=[5e-4, 1e-3, 2e-3], weight_decay=[0.01, 0.05, 0.1],
                                   label_smoothing=[0.0, 0.05, 0.1], batch_size=[64, 128],
                                   cfg_d_model=[64, 96], cfg_n_layers=[3, 4], cfg_drop_path=[0.1, 0.2],
                                   cfg_head_dropout=[0.2, 0.4])),
    "vanilla": (4, dict(epochs=[20, 30], lr=[5e-4, 1e-3, 2e-3], weight_decay=[0.01, 0.05],
                        label_smoothing=[0.05, 0.1], cfg_n_layers=[2, 3], cfg_dropout=[0.1, 0.2])),
    "bert": (6, dict(epochs=[30, 40], lr=[5e-4, 1e-3, 2e-3], weight_decay=[0.01, 0.05, 0.1],
                     label_smoothing=[0.0, 0.05, 0.1], batch_size=[64, 128],
                     cfg_n_layers=[2, 3], cfg_dropout=[0.1, 0.2])),
    "itransformer": (6, dict(epochs=[30, 40], lr=[5e-4, 1e-3, 2e-3], weight_decay=[0.01, 0.05, 0.1],
                             label_smoothing=[0.0, 0.05, 0.1], batch_size=[64, 128],
                             cfg_d_model=[64, 128], cfg_n_layers=[2, 3], cfg_dropout=[0.1, 0.2])),
    "repairnet": (6, dict(epochs=[30, 50], lr=[1e-3, 2e-3, 4e-3], label_noise=[0.0, 0.1, 0.2],
                          batch_size=[64, 128], weight_decay=[1e-4, 1e-2],
                          cfg_d_model=[64, 96], cfg_n_layers=[3, 4], cfg_dropout=[0.0, 0.1])),
    "t5": (4, dict(epochs=[20, 30], lr=[5e-4, 1e-3, 2e-3], weight_decay=[0.01, 0.05],
                   batch_size=[64, 128], cfg_dropout=[0.0, 0.1])),
    "gpt": (4, dict(epochs=[16, 24], lr=[5e-4, 1e-3, 2e-3], weight_decay=[0.01, 0.05],
                    batch_size=[64, 128], cfg_dropout=[0.0, 0.1])),
    # the pretrained models are ~10x slower per step on this CPU: two trials each,
    # learning rate and length only (layer sizes are fixed by the checkpoint)
    "gpt2": (2, dict(epochs=[6], lr=[1e-3], batch_size=[64])),
    "chronos": (2, dict(epochs=[8], lr=[1e-3], batch_size=[64])),
}
# trial 0: the recipe every model had before tuning (command-line defaults)
DEFAULT_TRIAL = {"gpt2": dict(epochs=6, lr=5e-4), "chronos": dict(epochs=8, lr=5e-4)}


def trials_for(name):
    n, space = SPACES[name]
    rng = random.Random(f"tune-{name}")
    out, seen = [DEFAULT_TRIAL.get(name, {})], set()
    tries = 0
    while len(out) < n and tries < 1000:
        tries += 1
        t = {k: rng.choice(v) for k, v in space.items()}
        key = json.dumps(t, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def command(name, trial, out, threads):
    script, arch, *_ = MODELS[name]
    cmd = [PY, "-u", script, "--data", "realistic", "--out", out]
    if arch:
        cmd += ["--arch", arch]
    if threads:
        cmd += ["--threads", str(threads)]
    cfg = {k[4:]: v for k, v in trial.items() if k.startswith("cfg_")}
    for k, v in trial.items():
        if not k.startswith("cfg_"):
            cmd += ["--" + k.replace("_", "-"), str(v)]
    if cfg:
        cmd += ["--config", json.dumps(cfg)]
    return cmd


def score(name, out):
    """Best validation score of a finished trial (higher is better), or None."""
    *_, hist_file, kind = MODELS[name]
    path = os.path.join(out, hist_file)
    if not os.path.exists(path):
        return None
    h = json.load(open(path))
    if kind == "disc":
        return max(r["val_type_acc"] + r["val_sensor_acc"] for r in h)
    if kind == "repair":
        return -min(r["val_median_nrmse"] for r in h)
    return max(r["val_type_acc"] + r["val_sensor_acc"] - 0.2 * r["val_repair_nrmse"] for r in h if r["epoch"] > 0)


def run_trial(name, k, trial, threads):
    out = os.path.join(TUNE, f"{name}_t{k}")
    ckpt = os.path.join(out, MODELS[name][2])
    done = os.path.join(out, "done.json")
    if os.path.exists(done):
        return json.load(open(done))
    os.makedirs(out, exist_ok=True)
    cmd = command(name, trial, out, threads)
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] start {name} t{k}: {trial}", flush=True)
    with open(os.path.join(out, "train.log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONWARNINGS": "ignore"})
    sc = score(name, out) if rc == 0 and os.path.exists(ckpt) else None
    rec = {"model": name, "trial": k, "params": trial, "score": sc, "rc": rc,
           "minutes": round((time.time() - t0) / 60, 1), "cmd": " ".join(cmd)}
    if rc == 0:
        json.dump(rec, open(done, "w"), indent=1)
    print(f"[{time.strftime('%H:%M:%S')}] done  {name} t{k}: score {sc}  rc {rc}  "
          f"({rec['minutes']} min)", flush=True)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slots", type=int, default=4, help="trials run at once")
    p.add_argument("--threads", type=int, default=2, help="CPU threads per trial")
    p.add_argument("--models", nargs="*", default=list(MODELS))
    args = p.parse_args()

    jobs = [(name, k, t) for name in args.models for k, t in enumerate(trials_for(name))]
    print(f"{len(jobs)} trials, {args.slots} at a time, {args.threads} threads each", flush=True)
    with ThreadPoolExecutor(args.slots) as pool:
        recs = list(pool.map(lambda j: run_trial(*j, args.threads), jobs))

    summary = {}
    for name in args.models:
        rs = [r for r in recs if r["model"] == name and r["score"] is not None]
        if not rs:
            print(f"{name}: no finished trial")
            continue
        best = max(rs, key=lambda r: r["score"])
        src = os.path.join(TUNE, f"{name}_t{best['trial']}")
        for f in MODELS[name][2:4]:
            shutil.copy(os.path.join(src, f), os.path.join(ROOT, f))
        summary[name] = {"best_trial": best["trial"], "best_params": best["params"],
                         "best_val_score": best["score"],
                         "default_val_score": next((r["score"] for r in rs if r["trial"] == 0), None),
                         "trials": sorted(rs, key=lambda r: -r["score"])}
        print(f"{name:<20} best t{best['trial']}  val {best['score']:.4f}  {best['params']}")
    os.makedirs("results", exist_ok=True)
    json.dump(summary, open("results/realistic_tuning.json", "w"), indent=1)


if __name__ == "__main__":
    main()
