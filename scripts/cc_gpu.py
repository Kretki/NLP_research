import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from detector.data import (
    domain,
    norm,
    processed_dir,
    random_seed,
    raw_data_dir,
    read,
    sha,
    shingles,
    write,
)
from detector.torch_model import TorchDetector, digest
from detector.web import topic
from scripts.estimate_cc_share import estimate
from scripts.fw_ranges import crawl_snapshots

output_dir = Path("results/gpu")


def ru_topic(document_text):
    word_stems = dict(
        news="новост|президент|выборы|полици|министр",
        technology="программ|сервер|гаджет|компьютер|технологи",
        science="наук|научн|исследован|университет",
        health="здоров|лечени|медицин|врач|больниц",
        sports="футбол|спорт|матч|тренер",
        food="рецепт|кухн|блюд|приготовлен",
        travel="путешеств|турист|отел|отпуск",
        education="школ|учител|обучен|студент",
        commerce="покуп|клиент|компани|стоимост|доставк|продаж",
        personal="меня|моя|мой|мне",
    )
    return next(
        (
            field_name
            for field_name, field_value in word_stems.items()
            if re.search(r"\b(" + field_value + r")", document_text, re.I)
        ),
        "other",
    )


def raw_records():
    for snapshot_name in crawl_snapshots:
        file_path = raw_data_dir / "fw_sample" / (snapshot_name + ".jsonl")
        metadata = json.loads(file_path.with_suffix(".json").read_text())
        assert digest(file_path) == metadata["sha256"]
        for document_record in read(file_path):
            yield "en", document_record
    russian_rows = pq.ParquetFile(next((raw_data_dir / "fw2").rglob("*.parquet")))
    for row_batch in russian_rows.iter_batches(512):
        for document_record in row_batch.to_pylist():
            yield "ru", document_record


def samples(max_count=512):
    previous_records = [
        document_record
        for dataset_name in ["pairs", "web", "fresh_web", "gpu_pairs", "ru_originals"]
        for document_record in read(processed_dir / (dataset_name + ".jsonl"))
    ]
    blocked_groups = {domain(document_record["source_url"]) for document_record in previous_records}
    word_list = set().union(
        *(shingles(document_record["text"]) for document_record in previous_records)
    )
    seen_hashes = set()
    frequency_counts = Counter()
    bin_edges = defaultdict(list)
    random_generator = random.Random(random_seed)
    for language_code, document_record in raw_records():
        crawl_year = int(str(document_record["date"])[:4])
        if crawl_year < 2018 or document_record["language_score"] < 0.85:
            continue
        hostname = domain(document_record["url"])
        if hostname in blocked_groups or not hostname:
            continue
        input_text = norm(document_record["text"])
        document_hash = sha(input_text.casefold())
        if document_hash in seen_hashes or len(input_text) < 200 or "\ufffd" in input_text:
            continue
        word_ngrams = shingles(input_text[:700])
        if not word_ngrams or len(word_ngrams & word_list) > 0.25 * len(word_ngrams):
            continue
        seen_hashes.add(document_hash)
        lookup_key = (crawl_year, language_code)
        frequency_counts[lookup_key] += 1
        sample_index = (
            len(bin_edges[lookup_key])
            if len(bin_edges[lookup_key]) < max_count
            else random_generator.randrange(frequency_counts[lookup_key])
        )
        if sample_index >= max_count:
            continue
        data_item = dict(
            id=document_hash,
            year=crawl_year,
            lang=language_code,
            domain=hostname,
            date=document_record["date"],
            warc_id=document_record["id"],
            dump=document_record["dump"],
            topic=topic(input_text[:3000]) if language_code == "en" else ru_topic(input_text[:3000]),
            text=input_text,
            length=len(input_text),
        )
        if sample_index == len(bin_edges[lookup_key]):
            bin_edges[lookup_key].append(data_item)
        else:
            bin_edges[lookup_key][sample_index] = data_item
    return [
        document_record for field_name in sorted(bin_edges) for document_record in bin_edges[field_name]
    ], {str(field_name): field_value for field_name, field_value in frequency_counts.items()}


def main():
    detector_model = TorchDetector()
    evaluations = json.loads((output_dir / (detector_model.model_name + ".json")).read_text())
    assert (
        digest("data/cache/fw_inputs.jsonl")
        == json.loads(Path("data/manifests/fw_sample.json").read_text())["sha256"]
    )
    document_rows = list(read("data/cache/fw_inputs.jsonl"))
    frequency_counts = json.loads(Path("data/manifests/fw_sample.json").read_text())["eligible"]
    for batch_start in range(0, len(document_rows), 32):
        batch_records = document_rows[batch_start : batch_start + 32]
        for document_record, model_score in zip(
            batch_records,
            detector_model.predict([sample_record["text"] for sample_record in batch_records]),
            strict=True,
        ):
            document_record.update(
                score=float(model_score), pred=int(model_score >= detector_model.threshold)
            )
            del document_record["text"]
    write(output_dir / "cc_predictions.jsonl", document_rows)
    summarize(evaluations, document_rows, frequency_counts, detector_model.profile())


def summarize(
    evaluations,
    document_rows,
    frequency_counts,
    run_profile,
    *,
    destination=output_dir,
    references=None,
):
    references = references or {"ru": "fresh_ru", "en": "fresh_web"}
    random_generator = np.random.default_rng(random_seed)
    sampling_log = dict(eligible=frequency_counts, profile=run_profile, groups={})
    with (destination / "cc_share.csv").open("w") as output_stream:
        csv_writer = csv.writer(output_stream)
        csv_writer.writerow("year lang domain n_docs raw_share corrected_share ci_low ci_high".split())
        for crawl_year, language_code in sorted(
            {(sample_row["year"], sample_row["lang"]) for sample_row in document_rows}
        ):
            reference_name = references[language_code]
            reference_metrics = evaluations[reference_name]
            year_records = [
                document_record
                for document_record in document_rows
                if document_record["year"] == crawl_year and document_record["lang"] == language_code
            ]
            top_scores = [
                site_domain
                for site_domain, document_count in Counter(
                    document_record["domain"] for document_record in year_records
                ).most_common(10)
            ]
            topic_names = sorted(
                {"topic/" + document_record["topic"] for document_record in year_records}
            )
            for lookup_key in ["ALL"] + top_scores + topic_names:
                subset_rows = [
                    document_record
                    for document_record in year_records
                    if lookup_key
                    in ["ALL", document_record["domain"], "topic/" + document_record["topic"]]
                ]
                data_values, metadata = estimate(
                    subset_rows,
                    (reference_metrics["fp"], reference_metrics["n_neg"]),
                    (reference_metrics["tp"], reference_metrics["n_pos"]),
                    random_generator,
                    boundary=True,
                )
                csv_writer.writerow([crawl_year, language_code, lookup_key, *data_values])
                sampling_log["groups"][f"{crawl_year}/{language_code}/{lookup_key}"] = dict(
                    reference=reference_name, **metadata
                )
                if lookup_key == "ALL":
                    print(crawl_year, language_code, data_values, flush=True)
    (destination / "cc_uncertainty.json").write_text(json.dumps(sampling_log, indent=2))


if __name__ == "__main__":
    import sys

    if "--reuse" in sys.argv:
        previous = json.loads((output_dir / "cc_uncertainty.json").read_text())
        run_profile = previous["profile"]
        evaluations = json.loads((output_dir / (run_profile["model"] + ".json")).read_text())
        summarize(
            evaluations,
            list(read(output_dir / "cc_predictions.jsonl")),
            previous["eligible"],
            run_profile,
        )
    elif "--prepare" in sys.argv:
        document_rows, frequency_counts = samples()
        write("data/cache/fw_inputs.jsonl", document_rows)
        source_names = [
            json.loads(file_path.read_text())
            for file_path in sorted((raw_data_dir / "fw_sample").glob("*.json"))
        ]
        Path("data/manifests/fw_sample.json").write_text(
            json.dumps(
                dict(
                    eligible=frequency_counts,
                    n=len(document_rows),
                    sha256=digest("data/cache/fw_inputs.jsonl"),
                    sources=source_names,
                ),
                indent=2,
            )
        )
        print(len(document_rows), frequency_counts)
    else:
        main()
