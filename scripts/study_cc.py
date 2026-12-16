"""Сценарные оценки по срезам Common Crawl."""

from collections import Counter

from detector.ensemble import Stack
from scripts.estimate_cc_share import estimate
from scripts.study_data import (
    Path,
    dataset_dir,
    digest,
    domain,
    fingerprint,
    json,
    np,
    pd,
    random_seed,
    read,
    results_dir,
    write,
)


def main():
    source_name = Path("data/cache/fw_inputs.jsonl")
    assert (
        digest(source_name) == json.loads(Path("data/manifests/fw_sample.json").read_text())["sha256"]
    )
    blocked_groups = set(pd.read_parquet("public.parquet").url.map(domain))
    seen_fingerprints = set()
    for file_path in [
        dataset_dir / "public.jsonl",
        dataset_dir / "archive.jsonl",
        dataset_dir / "external.jsonl",
        "data/processed/dataset.jsonl",
    ]:
        for input_row in read(file_path):
            if input_row.get("part") in ("locked", "dev"):
                continue
            seen_fingerprints.add(fingerprint(input_row["text"]))
            if "source_url" in input_row:
                blocked_groups.add(domain(input_row["source_url"]))
            if "site" in input_row:
                blocked_groups.add(input_row["site"])
    document_rows = [
        document_record
        for document_record in read(source_name)
        if document_record["domain"] not in blocked_groups
        and fingerprint(document_record["text"]) not in seen_fingerprints
    ]
    print("retained", len(document_rows), flush=True)
    detector_model = Stack("cuda")
    source_records = []
    for batch_start in range(0, len(document_rows), 32):
        subset_rows = document_rows[batch_start : batch_start + 32]
        model_scores = detector_model.predict(
            [document_record["text"] for document_record in subset_rows]
        )
        source_records.extend(
            [
                dict(
                    id=document_record["id"],
                    domain=document_record["domain"],
                    topic=document_record["topic"],
                    year=document_record["year"],
                    lang=document_record["lang"],
                    score=float(document_text),
                    pred=int(document_text >= 1.0),
                )
                for document_record, document_text in zip(subset_rows, model_scores)
            ]
        )
    write(dataset_dir / "cc.jsonl", source_records)
    validation_table = pd.read_csv(dataset_dir / "locked_predictions.csv")
    random_generator = np.random.default_rng(random_seed)
    summary_rows = []
    scenarios = []
    for crawl_year, language_code in sorted(
        {(source_record["year"], source_record["lang"]) for source_record in source_records}
    ):
        human_rows = validation_table[
            (validation_table.source == "archive") & (validation_table.lang == language_code)
        ]
        generated_rows = validation_table[
            (validation_table.source == "own")
            & (validation_table.label == 1)
            & (validation_table.lang == language_code)
        ]
        false_positive_counts = (int((human_rows.strict >= 1).sum()), len(human_rows))
        true_positive_counts = (int((generated_rows.strict >= 1).sum()), len(generated_rows))
        subset_rows = [
            document_record
            for document_record in source_records
            if document_record["year"] == crawl_year and document_record["lang"] == language_code
        ]
        top_scores = [
            group_name
            for group_name, unused_item in Counter(
                document_record["domain"] for document_record in subset_rows
            ).most_common(10)
        ]
        for group_name in (
            ["ALL"]
            + top_scores
            + sorted(set("topic/" + document_record["topic"] for document_record in subset_rows))
        ):
            panel_rows = [
                document_record
                for document_record in subset_rows
                if group_name in ["ALL", document_record["domain"], "topic/" + document_record["topic"]]
            ]
            sample_values, metadata = estimate(
                panel_rows, false_positive_counts, true_positive_counts, random_generator, boundary=True
            )
            summary_rows.append([crawl_year, language_code, group_name, *sample_values])
            if group_name == "ALL":
                scenarios.append(
                    dict(
                        year=crawl_year,
                        lang=language_code,
                        fp=false_positive_counts[0],
                        n_human=false_positive_counts[1],
                        tp=true_positive_counts[0],
                        n_ai=true_positive_counts[1],
                        **metadata,
                    )
                )
    pd.DataFrame(
        summary_rows, columns="year lang domain n_docs raw_share corrected_share ci_low ci_high".split()
    ).to_csv("cc_share.csv", index=False)
    (results_dir / "cc_scenarios.json").write_text(json.dumps(scenarios, indent=2))


if __name__ == "__main__":
    main()
