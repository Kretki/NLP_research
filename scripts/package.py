"""Build the offline archive and the small, reviewable source distribution."""

import argparse
import hashlib
import json
import shutil
import stat
import zipfile
from pathlib import Path

RELEASE = Path("release")
MODEL_CONFIG = Path("models/detector/selected.json")
ARCHIVE = RELEASE / "web_detector.zip"
SOURCE = RELEASE / "source.zip"
SUMMARY = {
    "reports/report.pdf": "report.pdf",
    "results/public/comparison.csv": "comparison.csv",
    "results/public/detector.csv": "predictions.csv",
    "results/public/detector.json": "metrics.json",
    "data/manifests/detector/dataset.jsonl": "dataset_index.jsonl",
    "cc_share.csv": "cc_share.csv",
}
DOCS = ["README.md", "REPRODUCE.md", "data/DATASET.md"]
COMMON = [
    *DOCS,
    "predict.py",
    "requirements.txt",
    "requirements-classic.txt",
    "requirements-torch.txt",
    "requirements-research.txt",
    "scripts/__init__.py",
    "scripts/public.py",
    "scripts/evaluate_web.py",
    "configs/run.json",
    "detector/__init__.py",
    "detector/torch_model.py",
    "detector/inference.py",
    "detector/data.py",
    "detector/web.py",
    "tests/smoke.jsonl",
    "cc_share.csv",
    "data/manifests/detector/delivery.json",
    "data/manifests/detector/dataset.jsonl",
    "results/public/detector.json",
    "results/public/comparison.csv",
    "results/detector/benchmark.json",
    "models/detector/selected.json",
    "reports/MMBERT_LICENSE.txt",
    "reports/report.pdf",
    "reports/figures/quality_holdout.png",
    "reports/figures/training_holdout.png",
    "evaluate.py",
]
SOURCE_ONLY = [
    ".gitignore",
    "baseline_tfidf.py",
    "pyproject.toml",
    "env.sh",
    "configs/*.json",
    "configs/*.txt",
    "scripts/*.py",
    "scripts/*.sh",
    "detector/*.py",
    "tests/*.py",
    "tests/smoke.csv",
    "reports/report.tex",
    "reports/public_table.tex",
    "experiments/detector/validation.csv",
    "data/manifests/assets.json",
    "data/manifests/gpu_assets.json",
    "data/manifests/detector/ranges.json",
    "data/manifests/detector/smollm.json",
    "results/detector/cc_assumptions.json",
    "results/detector/comparison.csv",
    "results/detector/detector.json",
    "results/detector/paired_bootstrap.json",
    "results/detector/similarity.json",
]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compress(archive, paths):
    temp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w") as z:
        for path in sorted(set(map(Path, paths))):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a local regular file: {path}")
            entry = zipfile.ZipInfo(path.as_posix())
            entry.external_attr = (stat.S_IFREG | (0o755 if path.suffix == ".sh" else 0o644)) << 16
            entry.compress_type = (
                zipfile.ZIP_STORED if path.suffix == ".safetensors" else zipfile.ZIP_DEFLATED
            )
            with path.open("rb") as src, z.open(entry, "w") as dest:
                shutil.copyfileobj(src, dest, length=1024**2)
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid ZIP checksum")
    temp.replace(archive)


def pack():
    cfg = json.loads(MODEL_CONFIG.read_text())
    for name, h in cfg["files"].items():
        if digest(name) != h:
            raise ValueError("Unexpected weights or tokenizer: " + name)
    compress(ARCHIVE, [*COMMON, *cfg["files"]])


def study():
    paths = set(map(Path, COMMON))
    for mask in SOURCE_ONLY:
        selected = list(Path(".").glob(mask))
        if not selected:
            raise FileNotFoundError(mask)
        paths.update(selected)
    if any(p.stat().st_size > 10 * 1024**2 for p in paths):
        raise ValueError("Unexpected large file in source distribution")
    compress(SOURCE, paths)


def sums():
    with (RELEASE / "SHA256SUMS").open("w") as f:
        for p in sorted(f for f in RELEASE.iterdir() if f.is_file() and f.name != "SHA256SUMS"):
            print(digest(p), p.name, file=f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-only", action="store_true", help="Rebuild only the source ZIP")
    args = parser.parse_args()
    RELEASE.mkdir(exist_ok=True)
    study()
    if not args.source_only:
        pack()
        for src, target in SUMMARY.items():
            shutil.copyfile(src, RELEASE / target)
        (RELEASE / "README.md").write_text(
            """# Детектор машинных веб-текстов

Для запуска достаточно [архива с весами](web_detector.zip). Распакуйте его целиком и выполните команды из README.md в корне распакованного каталога. Для работы без GPU предусмотрен режим CPU.

## Файлы для публикации

- [Исходный код](source.zip) соответствует составу репозитория. Архив не содержит весов.
- [Отчёт](report.pdf) содержит результаты, анализ ошибок и ограничения исследования.
- [Метрики](metrics.json), [прогнозы](predictions.csv) и [сравнение методов](comparison.csv) относятся к 4 113 документам публичной выборки.
- [Индекс датасета](dataset_index.jsonl) содержит разметку и хеши 3 317 записей без текстов сторонних сайтов.
- [Срезы Common Crawl](cc_share.csv) содержат данные по годам, языкам и доменам. Отрицательные результаты поправки сохранены для анализа смещения.

## Что разместить отдельно от Git

К странице релиза приложите один файл `web_detector.zip` размером около 542 МиБ. В него уже входят обученные веса, токенизатор и параметры. Дублировать веса отдельным вложением не требуется. Исходные веб-тексты, файлы организаторов с документами, локальные кэши и промежуточные модели в публикацию не входят.

Контрольные суммы можно проверить командой `sha256sum -c SHA256SUMS` в каталоге со всеми файлами комплекта.
""",
            encoding="utf-8",
        )
    sums()


if __name__ == "__main__":
    main()
