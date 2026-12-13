#!/usr/bin/env bash
set -euo pipefail
source env.sh
python -m scripts.train_gpu mmBERT-small full --windows 1
python -m scripts.train_gpu mmBERT-small full --windows 2
python -m scripts.train_gpu mmBERT-base full
python -m scripts.ru_holdout generate
python -m scripts.ru_holdout build
