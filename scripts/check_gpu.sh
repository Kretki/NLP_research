#!/usr/bin/env bash
set -euo pipefail
source env.sh
python -m unittest discover -s tests -v > experiments/gpu/tests_cuda.log 2>&1
python -m scripts.benchmark --device cuda > experiments/gpu/benchmark.log 2>&1
python -m scripts.test_gpu > experiments/gpu/test.log 2>&1
python -m scripts.cc_gpu > experiments/gpu/cc.log 2>&1
python -m scripts.robustness_gpu > experiments/gpu/robustness.log 2>&1
python -m scripts.compare_gpu > experiments/gpu/comparison.log 2>&1
