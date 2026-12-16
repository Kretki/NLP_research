"""Проверка ревизий и контрольных сумм."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

download_sources = [
    (
        "allenai/c4",
        "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
        "en/c4-train.00000-of-01024.json.gz",
        "8ef8d75b0e045dec4aa5123a671b4564466b0707086a7ed1ba8721626dfffbc9",
        "ODC-By",
    ),
    (
        "allenai/c4",
        "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
        "en/c4-validation.00000-of-00008.json.gz",
        "1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f",
        "ODC-By",
    ),
    (
        "facebook/belebele",
        "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
        "data/rus_Cyrl.jsonl",
        "e8b81853605b97e993af07a34ad2c0a48ccd8dab80956b0650a161e8fea00de5",
        "CC BY-SA 4.0",
    ),
    (
        "allenai/sciq",
        "2c94ad3e1aafab77146f384e23536f97a4849815",
        "data/test-00000-of-00001.parquet",
        "3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667",
        "CC BY-NC 3.0",
    ),
    (
        "openai/openai_humaneval",
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "openai_humaneval/test-00000-of-00001.parquet",
        "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
        "MIT",
    ),
    (
        "Qwen/Qwen2.5-0.5B",
        "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "model.safetensors",
        "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
        "Apache-2.0",
    ),
    (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "model.safetensors",
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        "Apache-2.0",
    ),
    (
        "Qwen/Qwen3.5-0.8B",
        "2fc06364715b967f1860aea9cf38778875588b17",
        "model.safetensors-00001-of-00001.safetensors",
        "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
        "Apache-2.0",
    ),
    (
        "EleutherAI/pythia-410m",
        "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
        "model.safetensors",
        "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b",
        "Apache-2.0",
    ),
    (
        "ibm-granite/granite-3.1-1b-a400m-instruct",
        "0da7a48b0276d500ce5922fd2b33944091fc6c09",
        "model.safetensors",
        "ac02591061f1344027a7e7b11dbb4143f75f166c47dc09b742f5de3ab1dde1d1",
        "Apache-2.0",
    ),
]


def run():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--download", action="store_true")
    arguments = argument_parser.parse_args()
    for directory_path in (
        "models/base",
        "data/raw",
        "data/processed",
        "data/cache",
        "data/generated",
        "data/manifests",
        "experiments",
        "results",
        "reports/figures",
    ):
        Path(directory_path).mkdir(exist_ok=True, parents=True)
    source_records = []
    for repository, revision_id, source_file, file_digest, license_name in download_sources:
        is_model_file = source_file.endswith("safetensors")
        root_dir = Path("models/base") / repository.split("/")[-1]
        destination = (
            root_dir / source_file
            if is_model_file
            else Path("data/raw")
            / (
                {"allenai/sciq": "sciq.parquet", "openai/openai_humaneval": "humaneval.parquet"}.get(
                    repository, Path(source_file).name
                )
            )
        )
        elapsed_seconds = None
        if not destination.exists() and arguments.download:
            from huggingface_hub import hf_hub_download, snapshot_download

            start_time = time.monotonic()
            if is_model_file:
                if root_dir.is_symlink():
                    raise ValueError("Перезапись внешнего кэша запрещена.")
                snapshot_download(
                    repository,
                    revision=revision_id,
                    local_dir=root_dir,
                    max_workers=1,
                    allow_patterns=[
                        "*.json",
                        "*.safetensors",
                        "*.txt",
                        "*.jinja",
                        "LICENSE*",
                        "README*",
                    ],
                )
            else:
                shutil.copyfile(
                    hf_hub_download(repository, source_file, repo_type="dataset", revision=revision_id),
                    destination,
                )
            elapsed_seconds = time.monotonic() - start_time
        with destination.open("rb") as input_stream:
            actual_value = hashlib.file_digest(input_stream, "sha256").hexdigest()
        if actual_value != file_digest:
            raise ValueError(
                f"Контрольная сумма файла {destination} не совпадает. Получено {actual_value}"
            )
        print(destination, actual_value, flush=True)
        source_records.append(
            dict(
                repo=repository,
                url="https://huggingface.co/" + ("" if is_model_file else "datasets/") + repository,
                revision=revision_id,
                license=license_name,
                file=source_file,
                local=str(destination),
                sha256=actual_value,
                bytes=destination.stat().st_size,
                download_s=elapsed_seconds,
            )
        )
    Path("data/manifests/assets.json").write_text(json.dumps(source_records, indent=2))


if __name__ == "__main__":
    run()
