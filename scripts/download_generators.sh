#!/usr/bin/env bash
set -euo pipefail
function fetch_rewrite_generator() {
  local repo=$1 revision=$2 dir="models/base/${1#*/}"
  if [[ -L "$dir" ]]; then
    echo "Keeping existing symlink $dir"
    return
  fi
  hf download "$repo" --revision "$revision" --local-dir "$dir" --include '*.json' --include '*.safetensors' --include 'tokenizer*' --include '*jinja' --include 'LICENSE*' --include 'README.md' --include 'merges.txt'
}
fetch_rewrite_generator Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c
fetch_rewrite_generator microsoft/Phi-4-mini-instruct cfbefacb99257ffa30c83adab238a50856ac3083
