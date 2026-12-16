"""Разбиение исходных страниц и связанных вариантов."""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from detector.data import domain, lang, read, sha, write

dataset_dir = Path("data/study")
transfer_dir = Path("experiments/transfer")
results_dir = Path("results/study")
manifest_dir = Path("models/study")
for root_dir in [dataset_dir, results_dir, manifest_dir]:
    root_dir.mkdir(exist_ok=True, parents=True)
random_seed = 47291


def uid(identifier_input):
    return sha(identifier_input)[:20]


def digest(file_path):
    with open(file_path, "rb") as input_stream:
        return hashlib.file_digest(input_stream, "sha256").hexdigest()


def array(file_path):
    json_decoder = json.JSONDecoder()
    with open(file_path, encoding="utf-8-sig") as input_stream:
        read_buffer = input_stream.read(1048576).lstrip()
        assert read_buffer[0] == "["
        buffer_position = 1
        while True:
            while buffer_position < len(read_buffer) and read_buffer[buffer_position] in ", \r\n\t":
                buffer_position += 1
            if buffer_position < len(read_buffer) and read_buffer[buffer_position] == "]":
                break
            try:
                input_row, buffer_position = json_decoder.raw_decode(read_buffer, buffer_position)
            except json.JSONDecodeError:
                data_block = input_stream.read(1048576)
                if not data_block:
                    raise
                read_buffer = read_buffer[buffer_position:] + data_block
                buffer_position = 0
                continue
            yield input_row


def fingerprint(document_text):
    return sha(" ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", document_text).casefold())))


def stats():
    source_path = dataset_dir / "detect/Ternary/trinary_general_open.json"
    frequency_counts = Counter()
    matched_records = set()
    dataset_stats = {}
    for row_index, document_record in enumerate(array(source_path)):
        frequency_counts[
            (
                document_record["lang"],
                document_record["split"],
                document_record["domain"],
                document_record["model"],
            )
        ] += 1
        matched_records.add(document_record["lang"])
        if document_record["lang"] in ["english", "russian", "en", "ru"]:
            dataset_stats.setdefault(
                str((document_record["lang"], document_record["split"], document_record["model"])), []
            ).append(fingerprint(document_record["human_written_text"]))
    print(matched_records, frequency_counts.most_common(5))
    print(
        {
            field_name: (len(field_value), len(set(field_value)))
            for field_name, field_value in dataset_stats.items()
        }
    )
    pd.DataFrame(
        [(*field_name, sample_count) for field_name, sample_count in frequency_counts.items()],
        columns=["language", "part", "domain", "generator", "n"],
    ).to_csv(results_dir / "detect_counts.csv", index=False)
    print(
        Counter(
            {
                domain_name: sum(
                    record_count
                    for (
                        language_code,
                        split_name,
                        domain_or_kind,
                        model_name,
                    ), record_count in frequency_counts.items()
                    if domain_or_kind == domain_name
                )
                for language_code, split_name, domain_name, model_name in frequency_counts
            }
        )
    )
    for dataset_type in ["classification", "detection"]:
        source_path = dataset_dir / dataset_type / "train.jsonl"
        if not source_path.exists():
            continue
        frequency_counts = Counter()
        for document_record in read(source_path):
            frequency_counts[
                document_record["lang"],
                document_record["data_type"],
                document_record["label"],
                document_record.get("prompt_type"),
                document_record["model"],
            ] += 1
        pd.DataFrame(
            [(*field_name, sample_count) for field_name, sample_count in frequency_counts.items()],
            columns=["language", "domain", "label", "prompt", "generator", "n"],
        ).to_csv(results_dir / (dataset_type + "_counts.csv"), index=False)


def sources(language_code):
    from detector.data import raw_data_dir

    if language_code == "en":
        for parquet_path in sorted((raw_data_dir / "fw_sample").glob("201*.jsonl")):
            yield from (("fineweb", source_record) for source_record in read(parquet_path))
        yield from (
            ("c4", source_record) for source_record in read(next(raw_data_dir.glob("c4-train*gz")))
        )
    else:
        for parquet_path in [
            dataset_dir / "russian.jsonl",
            *sorted((raw_data_dir / "detector").glob("ru-*.jsonl")),
        ]:
            yield from (("fineweb2", document_record) for document_record in read(parquet_path))
        for parquet_batch in pq.ParquetFile(
            next((raw_data_dir / "fw2").rglob("*.parquet"))
        ).iter_batches(256):
            yield from (("fineweb2", source_record) for source_record in parquet_batch.to_pylist())


def blocked():
    from scripts.corpus import previous

    blocked_ids = set()
    blocked_fingerprints = set()
    for document_record in [*previous(), *read("data/processed/dataset.jsonl")]:
        blocked_ids.add(domain(document_record["source_url"]))
        blocked_fingerprints.add(fingerprint(document_record["text"]))
    for file_path in ["results/cc_predictions.jsonl", "results/detector/cc_predictions.jsonl"]:
        for document_record in read(file_path):
            blocked_ids.add(domain("https://" + document_record["domain"]))
    public_frame = pd.read_parquet("public.parquet")
    blocked_ids.update(public_frame.url.map(domain))
    blocked_fingerprints.update(public_frame.text.map(fingerprint))
    return blocked_ids, blocked_fingerprints


def archive():
    from detector.web import topic
    from scripts.cc_gpu import ru_topic

    blocked_ids, seen_ids = blocked()
    output_rows = []
    frequency_counts = {}
    for language_code in ["en", "ru"]:
        hostnames = set(blocked_ids)
        sample_pool = []
        candidate_count = 0
        for source_name, archive_record in sources(language_code):
            crawl_date = str(archive_record.get("date") or archive_record.get("timestamp"))
            if (
                not ("2013" <= crawl_date < "2020")
                or float(archive_record.get("language_score", 1)) < 0.93
            ):
                continue
            candidate_count += 1
            page_url = archive_record["url"]
            hostname = domain(page_url)
            if not hostname or hostname in hostnames:
                continue
            document_text = archive_record["text"].strip()
            if not 360 <= len(document_text) <= 20000 or "\ufffd" in document_text:
                continue
            if re.search(
                r"(?i)автоматическ\w+ перевод|translated (by|with)|google translate|машинный перевод|powered by translator|[\u4e00-\u9fff]|(.)\1{12}",
                document_text,
            ):
                continue
            if lang(document_text) != language_code or sum(
                map(str.isalpha, document_text)
            ) < 0.68 * len(document_text):
                continue
            word_list = re.findall(r"\w+", document_text.casefold())
            if (
                not word_list
                or len(set(word_list)) / len(word_list) < 0.24
                or len(set(zip(word_list, word_list[1:], word_list[2:]))) / len(word_list) < 0.77
            ):
                continue
            if len(re.findall(r"[.!?](?:\s|$)", document_text)) < 3:
                continue
            text_fingerprint = fingerprint(document_text)
            if text_fingerprint in seen_ids:
                continue
            seen_ids.add(text_fingerprint)
            hostnames.add(hostname)
            sample_pool.append(
                dict(
                    id=uid("a" + page_url),
                    group=uid("host:" + hostname),
                    text=document_text,
                    site=hostname,
                    lang=language_code,
                    label=0,
                    source=source_name,
                    url=page_url,
                    record=archive_record.get("id") or archive_record.get("url"),
                    date=crawl_date,
                    genre=(topic if language_code == "en" else ru_topic)(document_text[:3000]),
                    family="human",
                    kind="original",
                )
            )
            if len(sample_pool) >= 20000:
                break
        sample_pool.sort(key=lambda document_record: uid("study:" + document_record["site"]))
        print(language_code, candidate_count, len(sample_pool), flush=True)
        frequency_counts[language_code] = dict(scanned=candidate_count, pool=len(sample_pool))
        write(dataset_dir / f"pool_{language_code}.jsonl", sample_pool)
        # Разбиение по хешу домена до оценки.
        for row_index, document_record in enumerate(sample_pool[:4800]):
            dataset_split = (
                "locked"
                if row_index < 1150
                else "cal"
                if row_index < 2300
                else "dev"
                if row_index < 2800
                else "fit"
            )
            output_rows.append(dict(document_record, part=dataset_split))
        blocked_ids.update(hostnames)
    write(dataset_dir / "archive.jsonl", output_rows)
    (results_dir / "pool.json").write_text(json.dumps(frequency_counts, indent=2))
    print(Counter((archive_record["lang"], archive_record["part"]) for archive_record in output_rows))


def public():
    from sklearn.model_selection import StratifiedGroupKFold

    document_rows = pd.read_parquet("public.parquet")
    document_groups = document_rows.url.map(domain).to_numpy()
    true_labels = document_rows.label.to_numpy()

    def partition(sample_indices, partition_count, random_seed_value):
        partition_indices = np.full(len(document_rows), -1)
        for partition_index, (unused_item, validation_indices) in enumerate(
            StratifiedGroupKFold(partition_count, shuffle=True, random_state=random_seed_value).split(
                sample_indices, true_labels[sample_indices], document_groups[sample_indices]
            )
        ):
            partition_indices[sample_indices[validation_indices]] = partition_index
        return partition_indices

    sample_indices = np.arange(len(true_labels))
    split_indices = partition(sample_indices, 5, random_seed)
    text_parts = np.array(["cal", "dev", "fit", "fit", "fit"])[split_indices]
    assignments = {
        "id": document_rows.id,
        "site": list(map(lambda site_domain: uid("host:" + site_domain), document_groups)),
        "part": text_parts,
    }
    for random_seed_value in [2721, 9517]:
        outer_folds = partition(sample_indices, 3, random_seed_value)
        assignments[f"outer{random_seed_value}"] = outer_folds
        for row_index in range(3):
            calibration_mask = (
                partition(sample_indices[outer_folds != row_index], 5, random_seed + row_index) == 0
            )
            training_mask = (outer_folds != row_index) & ~calibration_mask
            inner_folds = partition(sample_indices[training_mask], 3, random_seed_value + row_index + 1)
            inner_folds[calibration_mask] = -2
            assignments[f"inner{random_seed_value}_{row_index}"] = inner_folds
    for model_name, selected_rows_mask in [("fit", text_parts == "fit"), ("all", text_parts != "cal")]:
        assignments[model_name] = partition(sample_indices[selected_rows_mask], 3, random_seed)
    fold_table = pd.DataFrame(assignments)
    assert fold_table.groupby("site").nunique().drop(columns="id").max().max() == 1
    fold_table.to_csv(results_dir / "folds.csv", index=False)
    write(
        dataset_dir / "public.jsonl",
        [
            dict(
                id=public_record.id,
                group=fold_table.site[row_index],
                text=public_record.text,
                label=int(public_record.label),
                lang=public_record.lang,
                family=re.split("[-0-9]", public_record.generator)[0],
                generator=public_record.generator,
                kind="rewrite" if public_record.label else "original",
                source="public",
                part=text_parts[row_index],
            )
            for row_index, public_record in enumerate(document_rows.itertuples())
        ],
    )
    print(pd.crosstab(text_parts, true_labels))


def group_part(group_id):
    partition_number = int(uid("split" + group_id), 16) % 100
    return (
        "fit"
        if partition_number < 55
        else "stack"
        if partition_number < 72
        else "dev"
        if partition_number < 85
        else "cal"
        if partition_number < 93
        else "locked"
    )


def example(
    data_source,
    group_id,
    language_code,
    document_text,
    class_label,
    generator_name,
    transformation_kind,
    genre_name,
    data_partition=None,
    **metadata,
):
    model_family = next(
        (
            model_family_name
            for model_family_name in (
                "qwen",
                "llama",
                "mistral",
                "gemini",
                "gpt",
                "deepseek",
                "gigachat",
                "yandex",
                "gemma",
                "human",
            )
            if model_family_name in generator_name.lower()
        ),
        generator_name,
    )
    return dict(
        id=uid(data_source + group_id + transformation_kind + document_text),
        source=data_source,
        group=group_id,
        part=data_partition or group_part(group_id),
        lang=language_code,
        label=class_label,
        generator=generator_name,
        family=model_family,
        kind=transformation_kind,
        genre=genre_name,
        text=document_text,
        **metadata,
    )


def detect():
    by_group = {}
    for document_record in array(dataset_dir / "detect/Ternary/trinary_general_open.json"):
        if document_record["lang"] not in ["english", "russian"] or document_record["domain"] not in [
            "News",
            "Webtext",
            "SEO",
            "Wiki",
        ]:
            continue
        generator_name = document_record["model"]
        is_test_record = document_record["split"] == "test"
        if ("gemini" in generator_name) != is_test_record:
            continue
        document_texts = [
            document_record[field_name]
            for field_name in ("human_written_text", "llm_generated_text", "llm_refined_text")
        ]
        if not all(
            sample_text and 220 <= len(sample_text) <= 20000 and "\ufffd" not in sample_text
            for sample_text in document_texts
        ):
            continue
        text_hashes = list(map(fingerprint, document_texts))
        if len(set(text_hashes)) < 3:
            continue
        group_id = uid("detect" + text_hashes[0])
        data_partition = "locked" if is_test_record else group_part(group_id)
        if not is_test_record and data_partition == "locked":
            continue
        token_rank = (int(not is_test_record), uid(group_id + generator_name))
        if group_id in by_group and by_group[group_id][0] <= token_rank:
            continue
        language_code = "ru" if document_record["lang"] == "russian" else "en"
        by_group[group_id] = (
            token_rank,
            [
                example(
                    "detect",
                    group_id,
                    language_code,
                    variant_text,
                    int(row_index > 0),
                    ["human", generator_name, "qwen-max"][row_index],
                    ["original", "generated", "refined"][row_index],
                    document_record["domain"],
                    data_partition,
                    origin_split=document_record["split"],
                )
                for row_index, variant_text in enumerate(document_texts)
            ],
        )
    return [field_value[1] for field_value in by_group.values()]


def trace():
    target_values = ["article", "news", "factual", "review"]
    document_pairs = defaultdict(dict)
    mixed_rows = {}
    for dataset_task in ["classification", "detection"]:
        for document_record in read(dataset_dir / dataset_task / "train.jsonl"):
            if document_record["data_type"] not in target_values or not document_record.get("topic_id"):
                continue
            group_id = uid("trace" + document_record["topic_id"])
            if int(group_id[:6], 16) % 10 > 1 and dataset_task == "classification":
                continue
            document_text = document_record["text"]
            if not (220 < len(document_text) < 16000) or "\ufffd" in document_text:
                continue
            source_label = document_record["label"]
            if dataset_task == "detection" and source_label != "mixed":
                continue
            prompt_kind = document_record["prompt_type"] or "original"
            if prompt_kind == "update" and source_label == "ai":
                prompt_kind = "update"
            character_intervals = document_record.get("ai_char_intervals", [])
            if source_label == "mixed" and (
                not character_intervals
                or not all(
                    0 <= interval_start < interval_end <= len(document_text)
                    for interval_start, interval_end in character_intervals
                )
                or any(
                    previous_interval[1] > next_interval[0]
                    for previous_interval, next_interval in zip(
                        character_intervals, character_intervals[1:]
                    )
                )
            ):
                continue
            mixed_example = example(
                "mixed" if source_label == "mixed" else "trace",
                group_id,
                "en" if document_record["lang"] == "eng" else "ru",
                document_text,
                {"human": 0, "ai": 1, "mixed": -1}[source_label],
                document_record["model"],
                prompt_kind,
                document_record["data_type"],
                intervals=character_intervals,
                topic_id=document_record["topic_id"],
            )
            if source_label == "mixed":
                if (
                    0
                    < sum(
                        interval_end - interval_start
                        for interval_start, interval_end in character_intervals
                    )
                    < len(document_text)
                ):
                    mixed_rows.setdefault(group_id, mixed_example)
            else:
                paired_records = document_pairs[group_id]
                prompt_kind = "update" if prompt_kind == "update" else source_label
                if (
                    prompt_kind not in paired_records
                    or paired_records[prompt_kind]["id"] > mixed_example["id"]
                ):
                    paired_records[prompt_kind] = mixed_example
    print("shared sampled topics", len(set(mixed_rows) & set(document_pairs)), flush=True)
    by_group = []
    for group_id, paired_records in document_pairs.items():
        if "human" in paired_records and "ai" in paired_records:
            document_rows = [paired_records["human"], paired_records["ai"]]
            if "update" in paired_records:
                document_rows.append(paired_records["update"])
            if group_id in mixed_rows:
                document_rows.append(mixed_rows.pop(group_id))
            by_group.append(document_rows)
    return by_group + [[document_record] for document_record in mixed_rows.values()]


def grad():
    document_groups = {}
    for parquet_batch in pq.ParquetFile(transfer_dir / "en/train.parquet").iter_batches(1024):
        for document_record in parquet_batch.to_pylist():
            human_text = document_record["human_source_text"]
            if (
                not human_text
                or document_record["binary_label"] != 0
                or "paraphrase" not in document_record["scenario"]
                or not 240 <= len(human_text) <= 9000
            ):
                continue
            group_id = uid("grad" + fingerprint(human_text))
            if group_id not in document_groups:
                document_groups[group_id] = [
                    example(
                        "grad",
                        group_id,
                        "en",
                        variant_text,
                        row_index,
                        document_record["generator_model"] if row_index else "human",
                        document_record["scenario"] if row_index else "original",
                        document_record["domain"],
                    )
                    for row_index, variant_text in enumerate([human_text, document_record["text"]])
                ]
        if len(document_groups) >= 2600:
            break
    print("grad", len(document_groups), flush=True)
    return list(document_groups.values())


def slop():
    parquet_file = pq.ParquetFile(dataset_dir / "slop/data/train.parquet")
    metadata = json.loads(parquet_file.schema_arrow.metadata[b"huggingface"])["info"]["features"]
    document_groups = defaultdict(dict)
    for parquet_batch in parquet_file.iter_batches(2048):
        for document_record in parquet_batch.to_pylist():
            group_id = uid("slop" + document_record["doc_id"])
            if int(group_id[:5], 16) % 60 or not 240 < len(document_record["text"]) < 14000:
                continue
            rewrite_kind = metadata["kind"]["names"][document_record["kind"]]
            class_label = 0 if rewrite_kind == "human" else (1 if document_record["label"] == 2 else -1)
            assert (document_record["target"] >= 0.75) == (class_label == 1)
            training_example = example(
                "slop",
                group_id,
                "en",
                document_record["text"],
                class_label,
                document_record["model"] or "human",
                rewrite_kind,
                document_record["dataset_id"],
                intensity=document_record["target"],
                words_changed=document_record["words_changed"],
                cos=document_record["cos_source"],
            )
            document_groups[group_id].setdefault(rewrite_kind, training_example)
    return [
        [source_group["human"]]
        + [
            document_record
            for sample_kind, document_record in source_group.items()
            if sample_kind != "human"
        ]
        for source_group in document_groups.values()
        if "human" in source_group and len(source_group) > 1
    ]


def news():
    document_groups = defaultdict(list)
    for article_type in ["original", "generated", "paraphrased"]:
        for document_record in pd.read_json(transfer_dir / (article_type + "_news.json")).to_dict(
            "records"
        ):
            group_id = uid("news" + str(document_record["id"]))
            document_groups[group_id].append(
                example(
                    "news",
                    group_id,
                    "ru",
                    document_record["text"],
                    int(article_type != "original"),
                    document_record["source"],
                    article_type
                    if article_type != "paraphrased"
                    else document_record["paraphrasing_type"],
                    "news",
                    "dev",
                )
            )
    return list(document_groups.values())


class Index:
    """Отбор кандидатов по хешам и проверка покрытия."""

    def __init__(duplicate_index):
        duplicate_index.shingle_buckets = defaultdict(list)
        duplicate_index.documents = []
        duplicate_index.exact_hashes = set()

    @staticmethod
    def shingles(document_text):
        import zlib

        word_list = re.findall(r"\w+", unicodedata.normalize("NFKC", document_text[:12000]).casefold())
        return {
            zlib.crc32(" ".join(word_group).encode())
            for word_group in zip(word_list, word_list[1:], word_list[2:], word_list[3:])
        }

    def add(duplicate_index, document_text, skip_similarity=False, group_start=None):
        text_fingerprint = fingerprint(document_text)
        if text_fingerprint in duplicate_index.exact_hashes:
            return "exact"
        candidate_shingles = duplicate_index.shingles(document_text)
        shingle_hashes = sorted(candidate_shingles)[:24]
        if not skip_similarity and len(candidate_shingles) >= 15:
            vote_counts = Counter(
                record_index
                for shingle_hash in shingle_hashes
                for record_index in duplicate_index.shingle_buckets.get(shingle_hash, ())
            )
            for record_index, shared_count in vote_counts.items():
                if shared_count < 3 or (group_start is not None and record_index >= group_start):
                    continue
                stored_shingles = duplicate_index.shingles(duplicate_index.documents[record_index])
                if len(stored_shingles) >= 15 and len(
                    candidate_shingles & stored_shingles
                ) >= 0.8 * min(len(candidate_shingles), len(stored_shingles)):
                    return "near"
        duplicate_index.exact_hashes.add(text_fingerprint)
        for shingle_hash in shingle_hashes:
            duplicate_index.shingle_buckets[shingle_hash].append(len(duplicate_index.documents))
        duplicate_index.documents.append(document_text)
        return ""


def external():
    grouping_keys = []
    for load_source in [news, detect, trace, grad, slop]:
        document_groups = load_source()
        print(load_source.__name__, len(document_groups), flush=True)
        frequency_counts = Counter()
        for document_rows in sorted(
            document_groups, key=lambda sample_record: uid("selection" + sample_record[0]["group"])
        ):
            group_sample = document_rows[0]
            data_source = group_sample["source"]
            data_partition = group_sample["part"]
            max_count = {"fit": 1800, "stack": 340, "dev": 230, "cal": 150, "locked": 220}[
                data_partition
            ]
            if data_source == "news":
                max_count = 480
            if data_source == "mixed":
                max_count = 800 if data_partition == "fit" else 130
            if frequency_counts[data_source, data_partition, group_sample["lang"]] >= max_count:
                continue
            frequency_counts[data_source, data_partition, group_sample["lang"]] += 1
            grouping_keys.append(document_rows)
    duplicate_index = Index()
    invalid_rows = Counter()
    for file_path in [dataset_dir / "public.jsonl", "data/processed/dataset.jsonl"]:
        for document_record in read(file_path):
            duplicate_index.add(document_record["text"], True)
    accepted = []
    for document_record in sorted(
        read(dataset_dir / "archive.jsonl"),
        key=lambda sample_record: (sample_record["part"] != "locked", sample_record["id"]),
    ):
        if duplicate_index.add(document_record["text"]):
            invalid_rows["archive"] += 1
        else:
            accepted.append(document_record["id"])
    (dataset_dir / "archive_keep.json").write_text(json.dumps(accepted))
    input_data = []
    for document_rows in sorted(
        grouping_keys,
        key=lambda sample_record: (
            sample_record[0]["part"] != "locked",
            sample_record[0]["source"] != "news",
            sample_record[0]["group"],
        ),
    ):
        # Близкие правки допустимы внутри одной группы.
        false_positive_counts = list(
            map(lambda document_record: fingerprint(document_record["text"]), document_rows)
        )
        if len(set(false_positive_counts)) != len(false_positive_counts):
            invalid_rows[document_rows[0]["source"] + "-ambiguous"] += 1
            continue
        first_group_index = len(duplicate_index.documents)
        for group_sample in document_rows:
            rejection_reason = duplicate_index.add(group_sample["text"], group_start=first_group_index)
            if rejection_reason:
                break
        if rejection_reason:
            invalid_rows[document_rows[0]["source"] + "-" + rejection_reason] += 1
            continue
        input_data += document_rows
    print("rejections", invalid_rows, flush=True)
    write(dataset_dir / "external.jsonl", input_data)
    for model_name, text_parts in [("tune", ["stack", "dev", "cal"]), ("locked", ["locked"])]:
        write(
            dataset_dir / (model_name + ".jsonl"),
            [
                document_record
                for document_record in input_data
                if document_record["part"] in text_parts and document_record["source"] != "mixed"
            ],
        )
    column_names = ["source", "part", "lang", "kind", "genre", "family", "label"]
    data_frame = pd.DataFrame(input_data)
    data_frame[column_names + ["id", "group"]].to_csv(results_dir / "external_folds.csv", index=False)
    data_frame.groupby(column_names).size().rename("n").to_csv(results_dir / "composition.csv")
    print(data_frame.groupby(["source", "part"]).group.nunique().unstack())
    assert data_frame.groupby("group").part.nunique().max() == 1
    assert data_frame.id.is_unique


if __name__ == "__main__":
    import sys

    for training_stage in sys.argv[1:]:
        dict(public=public, archive=archive, external=external, stats=stats)[training_stage]()
