#!/usr/bin/env bash
set -euo pipefail
source env.sh
python -m scripts.assets
python -m detector.data
python -m detector.web
python -m scripts.generate Qwen3.5-0.8B
python -m scripts.generate pythia-410m --batch 26 --quant
python -m scripts.generate Qwen2.5-0.5B-Instruct --mode extra --batch 24
python -m scripts.generate granite-3.1-1b-a400m-instruct
python -m scripts.assemble
python -m scripts.generate Qwen2.5-0.5B-Instruct --mode paraphrase --batch 24
python -m scripts.generate Qwen2.5-0.5B-Instruct --mode edit --batch 24 --batches 1
python -m scripts.assemble
python -m scripts.encode base
python -m scripts.encode judge
python -m detector.experiment
python -m scripts.freeze
python -m scripts.encode base --test
python -m scripts.encode judge --test
python -m scripts.test_models
python -m scripts.benchmark
python -m scripts.estimate_cc_share
python -m scripts.ablate
python -m scripts.diagnostics
python -m scripts.report
python -m unittest discover -s tests -v
