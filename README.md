# IoT Sensor Fault Detection with a Neural Network

A 1D convolutional network looks at a 128-step window of readings from the 4 sensors on one IoT node
(temperature, humidity, pressure, vibration) and predicts two things:

1. **Fault type**: `normal`, `stuck`, `drift`, `spike`, `noise` or `dropout`
2. **Which sensor** is faulty, or `none`

## Fault types

| Fault     | What happens to the signal                        | Real-world cause                    |
|-----------|---------------------------------------------------|-------------------------------------|
| stuck     | Value freezes at a constant                       | Firmware hang, frozen ADC           |
| drift     | Offset grows slowly over time                     | Calibration loss, sensor aging      |
| spike     | A few large outliers                              | EMI, loose wiring                   |
| noise     | Noise floor rises sharply                         | Degraded component, bad grounding   |
| dropout   | Reads 0                                           | Lost connection, power failure      |

## Data

`iot_fault/data.py` generates synthetic but realistic data. Healthy signals have slow environmental
cycles, temperature and humidity that move in opposite directions, and machine vibration at a
working frequency. In each faulty window, one sensor's fault starts at a random point and lasts to
the end of the window.

## Model

`iot_fault/model.py` normalizes each window per sensor, adds the first difference of each signal, and passes the result through 4
dilated Conv1d blocks. Global average and max pooling feed two classification heads. The model has
about 67k parameters and trains on a CPU in a few minutes.

### Transformer variant

`FaultTransformer` in the same file is an encoder-only, PatchTST-style transformer:

1. Same per-sensor normalization and first-difference channels as FaultNet.
2. A conv stem at full time resolution, so short spikes aren't averaged away.
3. A strided conv that cuts the 128 steps into 16 patches of 8. Each patch becomes one token.
4. A CLS token and a learned positional embedding, then 3 pre-norm encoder layers
   (`d_model=64`, 4 heads).
5. The CLS token plus mean and max pooling over the patches feeds the same two heads.

It has about 150k parameters. On the 5,000-window test set it matches the CNN: 98.8% fault-type
accuracy, 98.9% sensor accuracy and 99.4% fault recall. It does slightly better on `drift`
(recall 0.966 vs 0.947), because attention compares the start and end of the window directly.
It takes about 7 minutes to train for 20 epochs on a CPU, so it is slower than the CNN.

### Sensor transformer (best model)

`SensorTransformer` keeps a separate stream of tokens for each sensor instead of mixing all
sensors into one token:

1. Three features per sensor: the per-window z-score, its first difference, and the level from the
   dataset-wide normalizer. Per-window z-scoring alone hides absolute level, and level is what tells
   "reads 0" (dropout) apart from "frozen" (stuck).
2. A conv stem shared by all sensors, then patches of 8 steps: 4 sensors × 16 patches = 64 tokens,
   plus a learned sensor embedding and one CLS token per sensor.
3. 4 axial blocks (`d_model=64`, 4 heads). Each attends along time within a sensor, then across
   sensors at the same time step. Temperature and humidity should move together, so the sensor that
   breaks the pattern is the faulty one.
4. The sensor head scores each sensor from its own summary, plus a "none" score. The fault-type head
   reads the sensor summaries weighted by how likely each one is to be faulty.

It has about 245k parameters and uses stochastic depth instead of dropout inside the blocks (much
faster on a CPU), with label smoothing 0.05, AdamW (weight decay 0.05) and gradient clipping.
It trains on the same 20k windows in about 25 minutes (30 epochs, 4 CPU threads).

Accuracy on three fresh 5,000-window test sets (seeds 12345 / 777 / 2024):

| Model | Params | Fault type | Faulty sensor |
|-------|-------:|-----------:|--------------:|
| FaultNet (CNN) | 67k | 98.8 / 99.1 / 98.6 % | 98.9 / 99.1 / 98.9 % |
| FaultTransformer | 150k | 98.8 / 98.9 / 98.7 % | 98.9 / 99.1 / 98.8 % |
| **SensorTransformer** | 245k | **99.6 / 99.7 / 99.4 %** | **99.2 / 99.5 / 99.3 %** |

On seed 12345 it cuts fault-type errors from 60 to 20 (stuck recall 0.960 → 0.988, drift
0.966 → 0.987, dropout 0.993 → 1.000). Most of the errors left are drifts on temperature
predicted as humidity drifts, or the other way round. Healthy humidity is about −1.5 × temperature
plus a constant, so a ramp on either sensor breaks that relation in the same way. Only a small
kink at onset tells them apart, and slow cycles often hide it. Inference is about 1.3 ms per
window on a CPU, roughly 5–9× the other two models.

## Usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scikit-learn matplotlib

python train.py --epochs 20          # saves checkpoints/faultnet.pt
python evaluate.py                   # prints reports and saves plots to results/

# transformer variant
python train.py --arch transformer   # saves checkpoints/faultnet_transformer.pt
python evaluate.py --ckpt checkpoints/faultnet_transformer.pt
python repair_eval.py --ckpt checkpoints/faultnet_transformer.pt

# sensor transformer (best accuracy)
python train.py --arch sensor_transformer --threads 4   # saves checkpoints/faultnet_sensor_transformer.pt
python evaluate.py --ckpt checkpoints/faultnet_sensor_transformer.pt
```

## Repair: fixing the faulty readings

Once FaultNet has named the fault and the sensor, `iot_fault/repair.py` rebuilds that sensor's
readings from the point where it went bad. Only the faulty column is touched, and healthy windows
pass through unchanged.

| Fault | How it is repaired |
|-------|--------------------|
| stuck / dropout | Find where the flat line starts, then predict the signal beyond it |
| spike | Flag outliers against a robust model of the signal, replace them with the model's value |
| drift | Fit the natural signal plus a ramp that starts at an unknown time, then subtract the ramp |
| noise | Find where the noise floor jumps, replace that part with the fitted signal |

"The natural signal" comes from the best available model: a regression on the *other* sensors on
the node (temperature and humidity track each other), a sine fit for machine vibration, or holding
the last good value when nothing can predict the future.

```bash
python repair_eval.py            # detect, repair, and score against the clean signal
python repair_eval.py --oracle   # repair using the true labels (upper bound)
```

Error is NRMSE on the faulty sensor (RMSE against the clean signal divided by its std; 0 is perfect,
about 1 is no better than ignoring the signal). It writes `results/repair_examples.png`.

Median NRMSE over 2000 test windows, end to end:

| Fault | Before | After |
|-------|-------:|------:|
| stuck | 1.13 | 0.54 |
| drift | 1.91 | 0.52 |
| spike | 1.17 | 0.04 |
| noise | 1.65 | 0.35 |
| dropout | 10.8 | 0.56 |

Limits: pressure is smooth and no other sensor tracks it, so a stuck or dropped-out pressure sensor
can't be recovered well (it falls back to the last good value), and a pressure drift is left alone
when the fit isn't trustworthy. Stuck and dropout repairs are best-effort predictions, not recovered data.

## Demo: how the network learns each fault

```bash
python demo.py      # about 5 min on CPU, saves figures to demo/
```

- `demo/1_fault_gallery.png`: what each fault does to the signal
- `demo/2_learning_per_fault.png`: how well the network recognizes each fault type after every epoch
- `demo/3_adaptation.png`: the network's guesses on one example of each fault, from untrained to
  fully trained, with shading that shows which time steps drove its decision

## Generative transformers: one model that detects *and* repairs

All the models above are discriminative. A classification head scores every label at once, and
repair is a separate stage. `iot_fault/generative.py` adds two **generative** transformers. They
*write* their answer one token at a time, the way a language model writes text, and then keep
writing the clean readings of the broken sensor. Both are trained on the same data as the other
models (training seed 0, validation seed 1, 20k / 4k windows).

| | FaultGPT (decoder-only, GPT-2 layout) | FaultT5 (encoder-decoder, T5 / BART layout) |
|---|---|---|
| Reads the window | causally, as a prompt of 32 patch tokens | bidirectionally, in the encoder |
| Writes | `TYPE SENSOR ONSET` (3 tokens from one tied vocabulary) | `TYPE SENSOR`, then 16 patches of 8 clean readings |
| Repair | a second prompt `<REP> TYPE SENSOR`, then one clean reading per step from a Gaussian, using all sensors measured so far: a learned causal filter | each patch mixes the written value with the measured one through a copy gate (pointer-generator), so healthy readings pass through |
| Decoding | exact over all 6 × 5 (type, sensor) pairs, KV-cached | exact over all 6 × 5 pairs |
| Params | 606k | 886k |

Both are probabilistic. Sampling gives many plausible repairs and an uncertainty band
(`demo/8_sampled_repairs.png`).

**Exposure bias.** The first FaultGPT trained on the clean history only (teacher forcing). It
learned to copy its previous value: repair error was 0.32 with the true history but 2.49 when it
ran on its own outputs. The fix (in `FaultGPT.loss`) corrupts the history it conditions on with
jitter plus a random walk, which is how free-running errors pile up. It also uses parallel
scheduled sampling (Duckworth et al. 2019): half the history steps are the model's own one-step
predictions. Repair error then fell from 1.5 to 0.16.

```bash
python train_generative.py --arch t5  --threads 2     # ~45 min on a 4-core laptop CPU
python train_generative.py --arch gpt --threads 3     # ~50 min (14 epochs)
python benchmark.py                                   # every model + baselines, ~35 min
python demo_generative.py                             # figures 4-16 in demo/
```

`benchmark.py` uses the pretrained Chronos models (`pip install chronos-forecasting`, which
downloads `amazon/chronos-2` and `amazon/chronos-bolt-small` from Hugging Face on first use).
Pass `--skip-chronos` to run without them.

## Baselines: what to expect, and what available models achieve

`iot_fault/baselines.py` adds reference points so the neural numbers have context:

- **Random guess / majority class:** the floor. A model that always says "normal" is right 40%
  of the time.
- **Threshold rules:** hand-written checks for flat runs, zeros, outliers, noise-floor jumps and a
  ramp fit. Thresholds are set per sensor so that each rule fires on at most 0.5% of healthy
  training windows. There is no other training.
- **Gradient boosting + 65 hand-crafted features:** the classical ML baseline.
- **Isolation Forest:** unsupervised, fitted on healthy windows only. It can say *that* something
  is wrong, but not what or where.
- **Simple repairs:** hold the last good value; rolling median.
- **Chronos-2 and Chronos-Bolt (Amazon, pretrained, zero-shot):** current open time-series
  foundation models, used without any training on this data. They forecast the faulty sensor
  from its healthy past. Chronos-2 also gets the other three sensors as covariates. They are
  forecasters, not classifiers, so they are scored on repair only.

Repair "given the true labels" hands every method the true fault type and sensor, plus the true
onset for the methods that need one. "End to end" runs each repair on a detector's own
predictions: SensorTransformer for the rule-based and RepairNet repairs, and the generative models'
own written tokens for FaultGPT and FaultT5.

### Summary

Detection: mean over three 5,000-window test sets (seeds 12345 / 777 / 2024). Repair: median NRMSE
on the faulty sensor, 2,000 windows of seed 12345 (0 = perfect; about 1 = no better than ignoring
the signal). Full tables, including per-fault recall, per-fault repair error and timings, are in
`results/summary.md`; every number is in `results/benchmark.json`.

| Family | Model | Params | Fault type acc | Faulty sensor acc | Both right | False alarms | Repair NRMSE (true labels) | Repair NRMSE (end to end) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | Random guess | 0 | 16.9% | 20.0% | 3.2% | 83.9% | — | — |
| baseline | Majority class ("normal") | 0 | 39.8% | 39.8% | 39.8% | 0.0% | — | — |
| baseline | Threshold rules (calibrated) | 0 | 86.2% | 88.8% | 85.8% | 2.3% | — | — |
| baseline | Isolation Forest (unsupervised) | — | binary only: recall 81.9% | — | — | 4.1% | — | — |
| baseline | Gradient boosting + features | — | 98.4% | 98.2% | 97.7% | 0.1% | — | — |
| baseline | No repair / hold last value / rolling median | 0 | — | — | — | — | 1.42 / 1.11 / 1.07 | — |
| pretrained | Chronos-Bolt-small, zero-shot (univariate) | 48M | — | — | — | — | 0.94 | — |
| pretrained | Chronos-2, zero-shot (+ other sensors) | 119M | — | — | — | — | 0.53 | — |
| discriminative | iTransformer | 647k | 89.3% | 98.6% | 89.1% | 0.2% | — | — |
| discriminative | BERT-Tiny | 429k | 98.2% | 98.3% | 97.4% | 0.1% | — | — |
| discriminative | FaultTransformer (PatchTST-style) | 150k | 98.8% | 98.9% | 98.2% | 0.2% | — | — |
| discriminative | FaultNet (1D-CNN) | 67k | 98.8% | 99.0% | 98.4% | 0.0% | — | — |
| discriminative | Vanilla Transformer | 151k | 99.1% | 99.1% | 98.6% | 0.1% | — | — |
| discriminative | **SensorTransformer (axial)** | 245k | **99.5%** | 99.3% | **99.2%** | 0.1% | — | — |
| existing repair | Rule-based model fitting (repair.py) | 0 | — | — | — | — | 0.32 | 0.33 (with SensorTransformer) |
| existing repair | RepairNet | 134k | — | — | — | — | 0.34 | 0.35 (with SensorTransformer) |
| **generative** | **FaultT5** (encoder-decoder) | 886k | 99.4% | **99.4%** | 99.1% | 0.0% | 0.30 | 0.30 |
| **generative** | **FaultGPT** (decoder-only) | 606k | 99.3% | 99.3% | 98.9% | 0.1% | **0.17** | **0.18** |

What this shows:

- **The task is far from trivial.** Guessing gets 17% and calibrated threshold rules 86%. The
  rules catch only 22% of drifts, because a slow ramp looks like normal weather. Gradient boosting
  on good hand-made features reaches 98.4%. That is the bar a neural model has to beat, and every
  transformer except iTransformer does.
- **Generative detection matches the best discriminative model.** FaultT5 (99.4% / 99.4%) and
  FaultGPT (99.3% / 99.3%) are within 0.1–0.2 points of SensorTransformer (99.5% / 99.3%),
  without its hand-built axial attention. They are slower, at 1.4–2 ms per window against
  1.2 ms, and have 2.5–3.6× the parameters.
- **FaultGPT gives the best repair overall:** median NRMSE 0.17, half the error of the rule-based
  repair (0.32) and RepairNet (0.34). It improves 98% of faulty windows (rule-based: 81%). It
  stays at 0.18 end to end, using its own detected type, sensor and onset. It also writes an onset
  step: within 4 steps of the truth for 74% of faults, mean error 4 steps.
- **The rule-based repair still wins on spikes** (0.04 against 0.14 for FaultGPT). It keeps every
  good reading exactly and only replaces the outliers it flags.
- **Off-the-shelf foundation models help but don't match models trained on the data.** Zero-shot
  Chronos-2 with the other sensors as covariates reaches 0.53. Univariate Chronos-Bolt reaches
  0.94, barely better than holding the last value: without the other sensors there is little to
  go on.
- **Uncertainty:** FaultGPT's predicted intervals are slightly too narrow (its 90% interval covers
  84% of true readings). FaultT5's are much too narrow (52%), so treat its spread as
  qualitative. Both are well calibrated on detection (ECE 0.2% / 0.4%, `demo/16_calibration.png`).

### More demo figures (`python demo_generative.py`)

| Figure | What it shows |
|---|---|
| `demo/4_generative_learning_per_fault.png` | Per-fault recall and repair error for both generative models, epoch by epoch |
| `demo/5a_adaptation_gpt.png`, `5b_adaptation_t5.png` | Their guesses on six examples, from untrained to trained (as in figure 3) |
| `demo/6_what_the_models_write.png` | The tokens each model writes with their probabilities, plus FaultGPT's probability over the onset step drawn on the signal |
| `demo/7_repair_gallery.png` | One typical window per fault (not cherry-picked) repaired by FaultGPT, FaultT5, rule-based, RepairNet and Chronos-2, with 90% bands |
| `demo/8_sampled_repairs.png` | 30 sampled repairs per window: the spread of clean signals the generative models consider plausible |
| `demo/9_attention.png` | Where each model attends while writing the fault-type token |
| `demo/10_model_comparison.png` | Accuracy and repair error of every model and baseline |
| `demo/11_confusion_generative.png` | Confusion matrices (type and sensor) for FaultGPT and FaultT5 |
| `demo/12_repair_heatmap.png` | Repair error per fault × sensor for every repair method |
| `demo/13_accuracy_vs_fault_length.png` | Accuracy against how long the fault has lasted, all faults and drift only |
| `demo/14_inference_gallery.png` | 24 random test windows with SensorTransformer's, FaultGPT's and FaultT5's answers |
| `demo/15_error_cases.png` | The first mistakes the generative models make on the test set. Most are temperature/humidity drift mix-ups, the same confusion as SensorTransformer's |
| `demo/16_calibration.png` | Confidence vs accuracy for detection, and interval coverage for repair |

## Ideas for extending it

- **Real data:** the Intel Berkeley Lab sensor dataset, or the SKAB / NASA bearing datasets. Inject
  faults into their clean segments the same way `_inject_fault` does here.
- **Unsupervised detection:** train an autoencoder only on healthy windows and flag any window with
  high reconstruction error. This can catch faults the model never saw during training.
- **Edge deployment:** export the model with `torch.onnx.export` or quantize it to run on an ESP32 or
  Raspberry Pi.
