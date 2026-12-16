import collections
import json
import random
import re
from pathlib import Path

from detector.data import (
    clean,
    domain,
    lang,
    processed_dir,
    raw_data_dir,
    read,
    record,
    shingles,
    write,
)
from scripts.assemble import prose

training_config = json.loads(Path("configs/training.json").read_text())
dataset_dir = processed_dir / "detector"
manifest_dir = Path("data/manifests/detector")
generated_dir = Path("data/generated/detector")
model_names = {"ru": "Qwen3-4B", "en": "SmolLM3-3B", "test": "Phi-4-mini-instruct"}


def previous():
    for dataset_name in [
        "pairs",
        "gpu_pairs",
        "ru_originals",
        "ru_pairs",
        "originals",
        "gpu_originals",
        "web",
        "archive",
        "fresh_web",
    ]:
        yield from read(processed_dir / (dataset_name + ".jsonl"))


def candidates(language_code):
    if language_code == "en":
        for row_index, document_record in enumerate(read(next(raw_data_dir.glob("c4-train*gz")))):
            if row_index >= 10000:
                yield row_index, document_record
    else:
        for file_path in sorted((raw_data_dir / "detector").glob("ru-*.jsonl")):
            batch_offset = 1000 * int(file_path.stem.split("-")[1])
            for row_index, document_record in enumerate(read(file_path)):
                if document_record["language_score"] >= 0.96:
                    yield row_index + batch_offset, document_record


def prepare():
    for directory_path in (generated_dir, dataset_dir, manifest_dir):
        directory_path.mkdir(parents=True, exist_ok=True)
    earlier_samples = list(previous())
    hostnames = {domain(document_record["source_url"]) for document_record in earlier_samples}
    hostnames.update(
        document_record["domain"] for document_record in read("results/gpu/cc_predictions.jsonl")
    )
    hostnames.update(
        domain("https://" + document_record["domain"])
        for document_record in read("results/cc_predictions.jsonl")
    )
    word_ngrams = set().union(
        *(shingles(document_record["text"]) for document_record in earlier_samples)
    )
    random_generator = random.Random(training_config["seed"])
    output_rows = []
    for language_code, configuration in training_config["counts"].items():
        sample_pool = []
        for source_index, document_record in candidates(language_code):
            crawl_timestamp = document_record.get("timestamp") or document_record["date"]
            if not "2017" <= crawl_timestamp < "2020" or not 450 < len(document_record["text"]) < 1900:
                continue
            hostname = domain(document_record["url"])
            if not hostname or hostname in hostnames or "wiki" in hostname:
                continue
            document_text = prose(document_record["text"])
            if not 480 < len(document_text) < (
                1150 if language_code == "ru" else 1610
            ) or not document_text.endswith((".", "?", "!")):
                continue
            if (
                len(re.findall(r"[.!?] ", document_text)) < 4
                or not clean(document_text)
                or lang(document_text) != language_code
            ):
                continue
            if re.search(
                r"(?i)купить|доставк|корзин|заявк|зарегистр|комментари|подробн|читать далее|каталог|интернет-магазин|оплата|скачать|отзывы|прода[ём]|^[^а-яa-z]*\d|contact us|for sale|call now|book now|rating:|free trial|[<>]",
                document_text,
            ):
                continue
            text_shingles = shingles(document_text)
            if not text_shingles or len(text_shingles & word_ngrams) > 0.12 * len(text_shingles):
                continue
            word_ngrams.update(text_shingles)
            hostnames.add(hostname)
            data_item = record(
                "fineweb-2/rus_Cyrl/train" if language_code == "ru" else "c4",
                source_index,
                document_record["url"],
                document_text,
                "pending",
                crawl_timestamp,
            )
            if language_code == "ru":
                data_item.update(warc_id=document_record["id"], dump=document_record["dump"])
            sample_pool.append(data_item)
            if language_code == "en" and len(sample_pool) >= sum(configuration.values()) + 100:
                break
        print(language_code, len(sample_pool), flush=True)
        assert len(sample_pool) >= sum(configuration.values())
        random_generator.shuffle(sample_pool)
        for dataset_split, target_count in configuration.items():
            for unused_item in range(target_count):
                data_item = sample_pool.pop()
                data_item["split"] = dataset_split
                data_item["assigned"] = (
                    None
                    if dataset_split.endswith("human")
                    else model_names["test" if dataset_split == "test" else language_code]
                )
                output_rows.append(data_item)
    assert len({document_record["domain"] for document_record in output_rows}) == len(output_rows)
    write(dataset_dir / "originals.jsonl", output_rows)
    write(
        manifest_dir / "originals.jsonl",
        [
            {
                field_name: field_value
                for field_name, field_value in sample_record.items()
                if field_name != "text"
            }
            for sample_record in output_rows
        ],
    )
    print(
        collections.Counter(
            (document_record["lang"], document_record["split"]) for document_record in output_rows
        )
    )


if __name__ == "__main__":
    prepare()
