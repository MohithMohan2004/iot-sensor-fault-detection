#!/usr/bin/env bash
# Tune every model on the fixed realistic dataset (70/30 split), then score the winners
# on the untouched 30 % test part.
cd "$(dirname "$0")"
mkdir -p logs/pipeline
md5sum data/realistic_10k.npz data/realistic_split.npz > logs/tuning_data_md5.txt
echo "$(date '+%F %T') start tuning"
PYTHONWARNINGS=ignore .venv/bin/python -u tune_realistic.py --slots 4 --threads 2 > logs/tuning.log 2>&1 || echo "tuning exit $?"
echo "$(date '+%F %T') start benchmark"
PYTHONWARNINGS=ignore .venv/bin/python -u benchmark_realistic.py --mode trained --threads 8 > logs/pipeline/bench_realistic_trained.log 2>&1 || echo "benchmark exit $?"
md5sum -c logs/tuning_data_md5.txt
echo "$(date '+%F %T') all done"
