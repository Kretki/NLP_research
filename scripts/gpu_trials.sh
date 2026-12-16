#!/usr/bin/env bash
set -euo pipefail
source env.sh
for encoder_name in mmBERT-small mmBERT-base multilingual-e5-base; do
    python -m scripts.train_gpu "$encoder_name" frozen
done
python -m scripts.train_gpu multilingual-e5-base frozen --no-prefix
python -m scripts.train_gpu mmBERT-small partial --original
python -m scripts.train_gpu mmBERT-small partial
python -m scripts.train_gpu mmBERT-small full
python -m scripts.train_gpu mmBERT-small lora
python -m scripts.train_gpu mmBERT-base partial
python -m scripts.train_gpu multilingual-e5-base partial
