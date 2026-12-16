"""Сборка архива весов и проверка его содержимого."""

import argparse
import hashlib
import json
import shutil
import stat
import zipfile
from pathlib import Path

control_archive = Path("experiments/previous_release/files/web_detector.zip")
runtime_archive = Path("release/ensemble.zip")
manifest_path = Path("models/study/ensemble/manifest.json")
weight_suffixes = {".safetensors", ".npz"}


def digest(file_path):
    with open(file_path, "rb") as input_stream:
        return hashlib.file_digest(input_stream, "sha256").hexdigest()


def assets():
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_files = {}
    repository_files = {}
    for filename, expected_hash in metadata["files"].items():
        asset_path = Path(filename)
        if (
            asset_path.is_absolute()
            or ".." in asset_path.parts
            or asset_path.parts[:2]
            not in {("models", "base"), ("models", "study"), ("data", "study"), ("models", "gpu")}
        ):
            raise ValueError(f"Недопустимый путь в реестре модели — {filename}")
        if asset_path.suffix in weight_suffixes:
            model_files[filename] = expected_hash
        elif asset_path.suffix == ".json":
            repository_files[filename] = expected_hash
        else:
            raise ValueError(f"Неизвестный формат файла модели — {filename}")
    if not model_files:
        raise ValueError("В реестре отсутствуют веса модели.")
    return model_files, repository_files


def build():
    model_files, repository_files = assets()
    for file_path, expected_hash in (model_files | repository_files).items():
        if Path(file_path).is_symlink() or digest(file_path) != expected_hash:
            raise ValueError(f"Не удалось подтвердить целостность файла {file_path}.")
    runtime_archive.parent.mkdir(exist_ok=True)
    temporary_path = runtime_archive.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(temporary_path, "w") as archive_file:
            for file_path in sorted(model_files):
                archive_entry = zipfile.ZipInfo(file_path)
                archive_entry.external_attr = (stat.S_IFREG | 0o644) << 16
                with (
                    open(file_path, "rb") as input_stream,
                    archive_file.open(archive_entry, "w") as output_stream,
                ):
                    shutil.copyfileobj(input_stream, output_stream, length=1024**2)
        with zipfile.ZipFile(temporary_path) as archive_file:
            if archive_file.testzip() is not None:
                raise ValueError("Контрольная сумма архива ZIP не совпадает.")
        temporary_path.replace(runtime_archive)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(runtime_archive, len(model_files), digest(runtime_archive), flush=True)


def extract_weights(archive_path, root_dir):
    model_files = assets()[0]
    with zipfile.ZipFile(archive_path) as archive_file:
        if sorted(archive_file.namelist()) != sorted(model_files):
            raise ValueError("Состав архива не совпадает с перечнем весов модели.")
        for filename, expected_hash in model_files.items():
            extracted_path = archive_file.extract(filename, root_dir)
            if digest(extracted_path) != expected_hash:
                raise ValueError(f"Не совпала контрольная сумма весов {filename}.")
    return len(model_files)


def prepare_run(root_dir):
    """Изолированная проверка кода из репозитория и весов из ZIP."""
    repository_files = assets()[1]
    runtime_files = [
        Path("predict.py"),
        Path("tests/smoke.jsonl"),
        Path("configs/run.json"),
        manifest_path,
        *Path("detector").glob("*.py"),
        *map(Path, repository_files),
    ]
    for file_path in runtime_files:
        destination = root_dir / file_path
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(file_path, destination)
    return extract_weights(runtime_archive, root_dir)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--install", type=Path, help="Путь к архиву для установки весов")
    arguments = argument_parser.parse_args()
    if arguments.install:
        distribution = json.loads(Path("results/study/distribution.json").read_text(encoding="utf-8"))
        if digest(arguments.install) != distribution["sha256"]:
            argument_parser.error("Контрольная сумма архива весов не совпадает с опубликованной.")
        file_count = extract_weights(arguments.install, Path.cwd())
        print(f"Установлено и проверено файлов весов — {file_count}.")
    else:
        build()
