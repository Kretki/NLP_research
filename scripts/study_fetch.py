"""Получение и проверка публичных данных."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import HfApi, hf_hub_download

study_data_dir = Path("data/study")
dataset_repositories = dict(
    detect="WUJUNCHAO/DetectRL-X",
    classification="iitolstykh/LLMTrace_classification",
    detection="iitolstykh/LLMTrace_detection",
    slop="VoightKampffLabs/slop-detect-dataset-v6",
    lens="pangram/editlens_iclr",
    news="IlyaGusev/ru_news",
    raid="liamdugan/raid",
    beemo="toloka/beemo",
    grad="elisabeth-pl-pl/GRADTEX",
    coat="RussianNLP/coat",
    ru="seckur-tech/RuTextLLMDetect",
    fw="HuggingFaceFW/fineweb",
    fw2="HuggingFaceFW/fineweb-2",
)
model_repositories = dict(
    ruai="toiletsandpaper/russian-ai-text-detector-modernbert",
    voi="VoightKampffLabs/voi-slop-detect-380M",
    giga="iitolstykh/GigaCheck-Classifier-Multi",
    gigaloc="iitolstykh/GigaCheck-Detector-Multi",
    pawn="crayden/pawnplus",
    ruber="toiletsandpaper/russian-ai-text-detector-bert",
    frida="toiletsandpaper/russian-ai-text-detector-mini-frida",
    light="toiletsandpaper/russian-ai-text-detector-lightgbm",
    mdeb="microsoft/mdeberta-v3-base",
    xlm="FacebookAI/xlm-roberta-base",
    yandex="yandex/YandexGPT-5-Lite-8B-instruct-GGUF",
    gemma="google/gemma-3-4b-it-qat-q4_0-gguf",
    ministral="mistralai/Ministral-3-8B-Instruct-2512",
    mm="jhu-clsp/mmBERT-small",
)
repositories = dataset_repositories | model_repositories
default_files = {
    "detect": "Ternary/trinary_general_open.json",
    "classification": "train.jsonl",
    "detection": "train.jsonl",
}
metadata_dir = study_data_dir / "metadata"
registry_path = Path("configs/study_sources.json")


def info(lookup_key):
    file_path = metadata_dir / (lookup_key + ".json")
    if not file_path.exists():
        data_kind = "dataset" if lookup_key in dataset_repositories else "model"
        revision_id = (
            json.loads(registry_path.read_text()).get(lookup_key, {}).get("rev")
            if registry_path.exists()
            else None
        )
        parsed_object = HfApi(token=False).repo_info(
            repositories[lookup_key],
            repo_type=data_kind,
            files_metadata=True,
            revision=revision_id,
            timeout=45,
        )
        file_names = {
            repository_file.rfilename: repository_file.size
            for repository_file in parsed_object.siblings
        }
        response_body = dict(
            repo=repositories[lookup_key],
            rev=parsed_object.sha,
            kind=data_kind,
            gated=parsed_object.gated,
            license=(parsed_object.card_data or {}).get("license"),
            files=file_names,
        )
        file_path.write_text(json.dumps(response_body, indent=2))
    return json.loads(file_path.read_text())


def fetch(request_data):
    lookup_key, unused_item, requested_file = request_data.partition(":")
    try:
        metadata = info(lookup_key)
        if requested_file == "metadata":
            print(
                lookup_key, metadata["license"], metadata["gated"], len(metadata["files"]), flush=True
            )
            return
        if not requested_file:
            requested_file = default_files[lookup_key]
        if requested_file == "weights":
            field_names = [
                field_name
                for field_name in metadata["files"]
                if "/" not in field_name
                and field_name.endswith((".safetensors", ".json", ".txt", ".model"))
            ]
        else:
            field_names = [requested_file]
        for filename in field_names:
            start_time = time.time()
            downloaded_path = Path(
                hf_hub_download(
                    metadata["repo"],
                    filename,
                    repo_type=metadata["kind"],
                    revision=metadata["rev"],
                    token=False,
                    local_dir=study_data_dir / lookup_key,
                )
            )
            with downloaded_path.open("rb") as download_stream:
                sha256_digest = hashlib.file_digest(download_stream, "sha256").hexdigest()
            assert downloaded_path.stat().st_size == metadata["files"][filename]
            destination = metadata_dir / (lookup_key + ".hashes")
            text_hashes = json.loads(destination.read_text()) if destination.exists() else {}
            text_hashes.setdefault(
                filename,
                dict(
                    bytes=downloaded_path.stat().st_size,
                    sha256=sha256_digest,
                    seconds=round(time.time() - start_time, 3),
                ),
            )
            assert text_hashes[filename]["sha256"] == sha256_digest
            if registry_path.exists():
                known_groups = (
                    json.loads(registry_path.read_text())
                    .get(lookup_key, {})
                    .get("artifacts", {})
                    .get(filename)
                )
                if known_groups and known_groups["sha256"] != sha256_digest:
                    raise ValueError(f"Контрольная сумма файла {filename} не совпадает.")
            destination.write_text(json.dumps(text_hashes, indent=2))
            print(lookup_key, filename, text_hashes[filename], flush=True)
    except Exception as caught_error:
        print(
            lookup_key,
            "Ошибка",
            type(caught_error).__name__,
            str(caught_error).split("?")[0][:190],
            flush=True,
        )
        return False


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "tasks", nargs="+", help="Действие metadata, lock, name:weights или name:filename"
    )
    argument_parser.add_argument("--jobs", type=int, default=1)
    arguments = argument_parser.parse_args()
    metadata_dir.mkdir(exist_ok=True, parents=True)
    if arguments.tasks == ["prior"]:
        import shutil
        import subprocess

        log_path = Path("experiments/transfer")
        (log_path / "en").mkdir(parents=True, exist_ok=True)
        if fetch("grad:train.parquet") is False:
            raise SystemExit(1)
        shutil.copyfile(study_data_dir / "grad/train.parquet", log_path / "en/train.parquet")
        revision_id = "2d6477427de88ec8ad86698917fe16f49a556b81"
        for data_kind in ("original", "generated", "paraphrased"):
            source_filename = data_kind + "_news.json"
            page_url = f"https://raw.githubusercontent.com/CoffeBank/Ru-hard-detection-dataset/{revision_id}/main/news/{source_filename}"
            subprocess.run(
                ["curl", "-fsSL", "--max-time", "90", page_url, "-o", str(log_path / source_filename)],
                check=True,
            )
        return
    if arguments.tasks == ["lock"]:
        output_data = {}
        for file_path in sorted(metadata_dir.glob("*.json")):
            response_body = json.loads(file_path.read_text())
            response_body.pop("files")
            checksums_path = file_path.with_suffix(".hashes")
            response_body["artifacts"] = (
                json.loads(checksums_path.read_text()) if checksums_path.exists() else {}
            )
            output_data[file_path.stem] = response_body
        registry_path.write_text(json.dumps(output_data, indent=2) + "\n")
        return
    task_names = (
        [field_name + ":metadata" for field_name in repositories]
        if arguments.tasks == ["metadata"]
        else arguments.tasks
    )
    with ThreadPoolExecutor(max_workers=arguments.jobs) as sample_pool:
        if False in list(sample_pool.map(fetch, task_names)):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
