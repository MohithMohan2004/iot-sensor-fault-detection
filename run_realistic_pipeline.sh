#!/usr/bin/env bash
# Train every model on the realistic 70 % split and benchmark them on the 30 % test split.
#
#   bash run_realistic_pipeline.sh [PID_TO_WAIT_FOR]
#
# 1. (optional) wait for a running process to finish, e.g. the synthetic GPT-2 / Chronos-T5 runs
# 2. zero-shot: models trained on synthetic data, scored on the realistic test split
# 3. train all models on the realistic train split  -> checkpoints_realistic/
# 4. trained:   the same models trained on realistic data, scored on the same test split
# 5. synthetic benchmark again, so it includes the pretrained GPT-2 / Chronos-T5 models
# Logs: logs/pipeline/*.log
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
T=${THREADS:-6}
mkdir -p logs/pipeline checkpoints_realistic
export PYTHONWARNINGS=ignore

if [ "${1:-}" != "" ]; then
    echo "$(date '+%F %T') waiting for PID $1"
    while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi

run() {   # run NAME CMD...: log to logs/pipeline/NAME.log, keep going on failure
    local name=$1; shift
    echo "$(date '+%F %T') start $name"
    if "$@" > "logs/pipeline/$name.log" 2>&1; then
        echo "$(date '+%F %T') done  $name"
    else
        echo "$(date '+%F %T') FAILED $name (see logs/pipeline/$name.log)"
    fi
}

run bench_realistic_zeroshot $PY -u benchmark_realistic.py --mode zeroshot --threads $T

for arch in cnn transformer sensor_transformer vanilla bert itransformer; do
    run train_real_$arch $PY -u train.py --arch $arch --data realistic --threads $T
done
run train_real_repairnet $PY -u train_repair.py --data realistic
for arch in t5 gpt chronos gpt2; do
    run train_real_gen_$arch $PY -u train_generative.py --arch $arch --data realistic --threads $T
done

run bench_realistic_trained $PY -u benchmark_realistic.py --mode trained --threads $T
run bench_synthetic $PY -u benchmark.py --threads $T
# zero-shot again: its comparison column reads results/benchmark.json, now with the new models
run bench_realistic_zeroshot_final $PY -u benchmark_realistic.py --mode zeroshot --threads $T
echo "$(date '+%F %T') pipeline finished"
