#!/usr/bin/env bash
set -euo pipefail
hf download toloka/beemo --repo-type dataset --revision 9c014107fe9b85c4c784c1ce3a43b0b7b0a6d162 README.md data/train-00000-of-00001.parquet --local-dir data/raw/beemo
hf download HuggingFaceFW/fineweb-2 data/rus_Cyrl/test/000_00000.parquet --repo-type dataset --revision af9c13333eb981300149d5ca60a8e9d659b276b9 --local-dir data/raw/fw2
python -m scripts.fw_ranges
python -m scripts.fetch_pages
