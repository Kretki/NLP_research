#!/usr/bin/env bash
set -euo pipefail
function fetch_rewrite_generator() {
  local repository=$1 revision=$2 model_directory="models/base/${1#*/}"
  if [[ -L "$model_directory" ]]; then
    echo "Сохранена символическая ссылка $model_directory"
    return
  fi
  hf download "$repository" --revision "$revision" --local-dir "$model_directory" --include '*.json' --include '*.safetensors' --include 'tokenizer*' --include '*jinja' --include 'LICENSE*' --include 'README.md' --include 'merges.txt'
}
fetch_rewrite_generator Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c
fetch_rewrite_generator microsoft/Phi-4-mini-instruct cfbefacb99257ffa30c83adab238a50856ac3083
