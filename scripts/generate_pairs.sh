#!/usr/bin/env bash
set -euo pipefail
source env.sh
mkdir -p experiments/detector data/generated/detector
python -m scripts.rewrite ru >>experiments/detector/ru.log 2>&1
python -m scripts.rewrite en >>experiments/detector/en.log 2>&1
python -m scripts.clean_pairs train >experiments/detector/clean_train.log 2>&1
python -m scripts.rewrite test >>experiments/detector/phi.log 2>&1
python -m scripts.clean_pairs final >experiments/detector/clean_final.log 2>&1
