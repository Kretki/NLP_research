"""Оценка долей с учётом ошибок детектора."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from detector.data import (
    domain,
    lang,
    norm,
    processed_dir,
    random_seed,
    raw_data_dir,
    read,
    run_config,
    sha,
    shingles,
    write,
)
from detector.web import topic


def sample(file_path, max_count):
    # Раздельный отбор по году и языку.
    random_generator = random.Random(random_seed)
    excluded = list(read(processed_dir / "web.jsonl")) + list(read(processed_dir / "pairs.jsonl"))
    blocked_groups = {document_record["domain"] for document_record in excluded}
    blocked_groups.update(["wordpress.com"])
    word_ngrams = set().union(*(shingles(document_record["text"]) for document_record in excluded))
    seen_ids = set()
    frequency_counts = Counter()
    bin_edges = defaultdict(list)
    for input_row, document_record in enumerate(read(file_path)):
        crawl_year = int((document_record.get("timestamp") or document_record["date"])[:4])
        site_domain = domain(document_record["url"])
        if site_domain in blocked_groups or not site_domain:
            continue
        input_text = norm(document_record["text"])
        if len(input_text) < 200 or "\ufffd" in input_text:
            continue
        lookup_key = sha(input_text.casefold())
        if lookup_key in seen_ids:
            continue
        seen_ids.add(lookup_key)
        language_code = lang(input_text[:2000])
        if language_code not in ("en", "ru"):
            continue
        if "c4-validation" in str(file_path) and language_code != "en":
            continue
        original_ngrams = shingles(input_text[:600])
        if not original_ngrams or len(original_ngrams & word_ngrams) > 0.35 * len(original_ngrams):
            continue
        sample_bin = (crawl_year, language_code)
        frequency_counts[sample_bin] += 1
        sample_index = (
            len(bin_edges[sample_bin])
            if len(bin_edges[sample_bin]) < max_count
            else random_generator.randrange(frequency_counts[sample_bin])
        )
        if sample_index >= max_count:
            continue
        hostname = urlsplit(document_record["url"]).hostname.lower().removeprefix("www.")
        data_item = dict(
            id=lookup_key,
            text=input_text,
            year=crawl_year,
            lang=language_code,
            domain=hostname,
            topic=topic(input_text[:3000]),
            row=input_row,
            length=len(input_text),
        )
        if sample_index == len(bin_edges[sample_bin]):
            bin_edges[sample_bin].append(data_item)
        else:
            bin_edges[sample_bin][sample_index] = data_item
    return [
        document_record for lookup_key in sorted(bin_edges) for document_record in bin_edges[lookup_key]
    ], {str(field_name): field_value for field_name, field_value in frequency_counts.items()}


def estimate(
    document_rows, false_positive_counts, true_positive_counts, random_generator, *, boundary=False
):
    # Единица бутстрэпа — сайт.
    document_groups = defaultdict(list)
    for document_record in document_rows:
        document_groups[document_record["domain"]].append(document_record["pred"])
    sample_count = len(document_rows)
    observed_share = sum(document_record["pred"] for document_record in document_rows) / sample_count
    observed_fpr, observed_tpr = (
        false_positive_counts[0] / false_positive_counts[1],
        true_positive_counts[0] / true_positive_counts[1],
    )
    central_value = (
        (observed_share - observed_fpr) / (observed_tpr - observed_fpr)
        if observed_tpr != observed_fpr
        else None
    )
    bootstrap_trials = 3000
    if len(document_groups) > 1:
        domain_counts = np.array(
            [[sum(domain_rows), len(domain_rows)] for domain_rows in document_groups.values()]
        )
        bootstrap_draws = []
        for batch_start in range(0, bootstrap_trials, 50):
            bootstrap_weights = random_generator.poisson(1, (50, len(domain_counts)))
            sampled_counts, denominator = (bootstrap_weights @ domain_counts).T
            bootstrap_draws.extend(
                np.divide(
                    sampled_counts, denominator, out=np.full(50, observed_share), where=denominator != 0
                )
            )
        sampled_shares = np.array(bootstrap_draws)
    else:
        sampled_shares = (
            random_generator.binomial(sample_count, observed_share, bootstrap_trials) / sample_count
        )

    def posterior(event_counts):
        return random_generator.beta(
            event_counts[0] + 0.5, event_counts[1] - event_counts[0] + 0.5, bootstrap_trials
        )

    # При нулевой дисперсии используется эффективный размер по Кишу.
    if boundary and observed_share in (0, 1):
        effective_size = (
            sample_count
            * sample_count
            / sum(len(document_group) ** 2 for document_group in document_groups.values())
            if len(document_groups) > 1
            else sample_count
        )
        sampled_shares = posterior((effective_size * observed_share, effective_size))
    sampled_fpr, sampled_tpr = posterior(false_positive_counts), posterior(true_positive_counts)
    corrected = (sampled_shares - sampled_fpr) / (sampled_tpr - sampled_fpr)
    return [sample_count, observed_share, central_value, *np.quantile(corrected, [0.025, 0.975])], dict(
        sites=len(document_groups),
        inversions=float(np.mean(sampled_tpr <= sampled_fpr)),
        near_singular=float(np.mean(abs(sampled_tpr - sampled_fpr) < 0.05)),
        raw_interval=np.quantile(sampled_shares, [0.025, 0.975]).tolist(),
        sensitivity=[
            (observed_share - scenario_fpr) / (scenario_tpr - scenario_fpr)
            if abs(scenario_tpr - scenario_fpr) > 1e-10
            else None
            for scenario_fpr, scenario_tpr in [
                (observed_fpr, observed_tpr),
                (max(observed_fpr - 0.05, 0), min(1, observed_tpr + 0.1)),
                (min(observed_fpr + 0.05, 1), max(observed_tpr - 0.1, 0)),
            ]
        ],
    )


def main():
    from detector.runtime import Detector

    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--path", type=Path, default=next(raw_data_dir.glob("c4-validation*gz"), None)
    )
    argument_parser.add_argument("--limit", type=int, default=run_config["cc_limit"])
    argument_parser.add_argument("--output", default="results/cc_share_cpu.csv")
    arguments = argument_parser.parse_args()
    detector_model = Detector()
    metric_values = json.loads(Path("results/test.json").read_text())[detector_model.model_name][
        "web_test"
    ]
    false_positive_counts = (metric_values["fp"], metric_values["n_neg"])
    true_positive_counts = (metric_values["tp"], metric_values["n_pos"])
    document_rows, frequency_counts = sample(arguments.path, arguments.limit)
    print("eligible", frequency_counts, len(document_rows), flush=True)
    if not document_rows:
        raise ValueError("Выборка пуста.")
    for batch_start in range(0, len(document_rows), 32):
        subset_rows = document_rows[batch_start : batch_start + 32]
        for document_record, model_score in zip(
            subset_rows,
            detector_model.predict([document_record["text"] for document_record in subset_rows]),
            strict=True,
        ):
            document_record.update(
                score=float(model_score), pred=int(model_score >= detector_model.threshold)
            )
    write(
        "results/cc_predictions.jsonl",
        (
            {
                field_name: model_score
                for field_name, model_score in document_record.items()
                if field_name != "text"
            }
            for document_record in document_rows
        ),
    )
    random_generator = np.random.default_rng(random_seed)
    metadata = dict(
        eligible=frequency_counts,
        web_fp=false_positive_counts,
        web_tp=true_positive_counts,
        seed=random_seed,
        by_group={},
    )
    with open(arguments.output, "w", newline="") as output_stream:
        csv_writer = csv.writer(output_stream)
        csv_writer.writerow("year lang domain n_docs raw_share corrected_share ci_low ci_high".split())
        for crawl_year, language_code in sorted(
            set((document_record["year"], document_record["lang"]) for document_record in document_rows)
        ):
            data_partition = [
                document_record
                for document_record in document_rows
                if document_record["year"] == crawl_year and document_record["lang"] == language_code
            ]
            site_domains = [
                site_domain
                for site_domain, unused_item in Counter(
                    document_record["domain"] for document_record in data_partition
                ).most_common(15)
            ]
            topic_names = sorted({document_record["topic"] for document_record in data_partition})
            for model_name in (
                ["ALL"] + site_domains + ["topic/" + topic_name for topic_name in topic_names]
            ):
                subset_rows = [
                    document_record
                    for document_record in data_partition
                    if model_name
                    in ("ALL", document_record["domain"], "topic/" + document_record["topic"])
                ]
                data_values, metric_details = estimate(
                    subset_rows, false_positive_counts, true_positive_counts, random_generator
                )
                csv_writer.writerow([crawl_year, language_code, model_name, *data_values])
                metadata["by_group"][f"{crawl_year}/{language_code}/{model_name}"] = metric_details
    metadata["length_check"] = {}
    for lower_bound, upper_bound in [(0, 540), (540, 3501), (3501, 10000), (10000, 1_000_000_000)]:
        subset_rows = [
            document_record
            for document_record in document_rows
            if lower_bound <= document_record["length"] < upper_bound
        ]
        if subset_rows:
            metadata["length_check"][str(lower_bound)] = [
                len(subset_rows),
                sum(document_record["pred"] for document_record in subset_rows) / len(subset_rows),
            ]
    Path("results/cc_uncertainty.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
