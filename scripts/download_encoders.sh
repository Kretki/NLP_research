#!/usr/bin/env bash
set -euo pipefail
function fetch_detector_encoder() {
    local repo=$1 revision=$2 weights=$3
    time hf download "$repo" config.json tokenizer_config.json special_tokens_map.json tokenizer.json README.md "$weights" --revision "$revision" --local-dir "models/base/${repo#*/}"
}
fetch_detector_encoder jhu-clsp/mmBERT-small abc32620dd4f6ab06f5fbe905dc25f310618e09f pytorch_model.bin
fetch_detector_encoder jhu-clsp/mmBERT-base c5955035435e2bf121cde7f3c8863ef52ff35d82 pytorch_model.bin
fetch_detector_encoder intfloat/multilingual-e5-base d128750597153bb5987e10b1c3493a34e5a4502a model.safetensors
