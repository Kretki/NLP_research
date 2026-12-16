"""Независимые группы до выбора модели."""

import collections
import re
from pathlib import Path

import pyarrow.parquet as pq

from detector.data import lang, norm, processed_dir, raw_data_dir, read, record, sha, shingles, write
from detector.web import extract, topic
from scripts.assemble import audit

# Нумерация с нуля, правая граница исключена.
verified_passages = {
    0: (21, 29, 17, "ChatGPT", "written entirely by ChatGPT"),
    3: (4, 25, 25, "ChatGPT", "written entirely by ChatGPT"),
    4: (1, 23, 23, "ChatGPT", "written entirely by ChatGPT 4o"),
    6: (4, 31, 0, "Claude", "written by Claude"),
    8: (2, 21, 1, "Claude", "written by Claude"),
    10: (0, 34, 35, "Claude", "written by Claude"),
    11: (2, 17, 1, "Claude", "written and published by Claude Code"),
}
skipped_indices = {
    0,
    1,
    2,
    4,
    8,
    9,
    15,
    16,
    17,
    18,
    23,
    26,
    36,
    39,
    40,
    42,
    45,
    47,
    49,
    50,
    53,
    54,
    55,
    58,
    60,
    63,
    64,
    69,
    70,
    72,
    77,
    79,
    81,
    82,
    91,
    92,
    94,
    99,
    102,
    104,
    106,
    109,
    117,
    120,
    126,
    130,
    131,
    135,
    136,
    137,
    140,
    142,
}


def web():
    page_records = Path("configs/web_new.txt").read_text().splitlines()
    output_data = []
    for item_index, document_record in enumerate(
        archive_record
        for archive_record in read(processed_dir / "gpu_originals.jsonl")
        if archive_record["split"] == "fresh"
    ):
        if item_index in skipped_indices:
            continue
        output_data.append(
            dict(
                document_record,
                archive="https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00000-of-01024.json.gz#row="
                + str(document_record["row"]),
                topic=topic(document_record["text"]),
            )
        )
    for row_index, (
        lower_bound,
        upper_bound,
        evidence,
        prediction_model,
        evidence_text,
    ) in verified_passages.items():
        page_url = page_records[row_index]
        html_content = (raw_data_dir / (sha(page_url) + ".html")).read_text()
        text_lines = extract(html_content).splitlines()
        assert evidence_text in text_lines[evidence] and not lower_bound <= evidence < upper_bound
        article_text = norm(" ".join(text_lines[lower_bound:upper_bound]))
        assert lang(article_text) == "en" and not re.search(
            r"(?i)written (entirely )?by (chatgpt|claude)|https?://", article_text
        )
        document_record = record("published", row_index, page_url, article_text, "fresh")
        if row_index in (0, 4):
            document_record["domain"] = {0: "quadrant.org.au", 4: "xylon.me.uk"}[row_index]
        document_record.update(
            label=1,
            generator=prediction_model,
            generator_family=prediction_model,
            generation_type="published",
            label_confidence="Gold",
            provenance="article-specific disclosure",
            evidence=evidence_text,
            evidence_line=evidence,
            body_range=[lower_bound, upper_bound],
            html_sha256=sha(html_content),
            topic=topic(article_text),
        )
        output_data.append(document_record)
    previous_value = list(read(processed_dir / "web.jsonl")) + list(read(processed_dir / "pairs.jsonl"))
    assert not {document_record["domain"] for document_record in output_data} & {
        document_record["domain"]
        for document_record in previous_value + list(read(processed_dir / "gpu_originals.jsonl"))
        if document_record["split"] != "fresh"
    }
    assert len(set(document_record["domain"] for document_record in output_data)) == len(output_data)
    audit(previous_value + output_data)
    write(processed_dir / "fresh_web.jsonl", output_data)
    write(
        "data/manifests/fresh_web.jsonl",
        [
            {
                field_name: field_value
                for field_name, field_value in document_record.items()
                if field_name != "text"
            }
            for document_record in output_data
        ],
    )
    print("web", collections.Counter(document_record["label"] for document_record in output_data))


def beemo():
    existing_records = [
        document_record
        for dataset_name in ["pairs", "web", "gpu_pairs", "fresh_web"]
        for document_record in read(processed_dir / (dataset_name + ".jsonl"))
    ]
    seen_ids = {sha(norm(document_record["text"]).casefold()) for document_record in existing_records}
    word_ngrams = set().union(
        *(shingles(document_record["text"]) for document_record in existing_records)
    )
    accepted = set()
    document_rows = []
    for source_triple in pq.read_table(
        next((raw_data_dir / "beemo/data").glob("*.parquet"))
    ).to_pylist():
        if source_triple["prompt_id"] in accepted:
            continue
        memory_samples = [
            norm(source_triple[output_field] or "")
            for output_field in ("human_output", "model_output", "human_edits")
        ]
        text_hashes = [sha(sample_text.casefold()) for sample_text in memory_samples]
        if len(set(text_hashes)) != 3 or seen_ids.intersection(text_hashes):
            continue
        if any(
            len(sample_text) < 80 or "\ufffd" in sample_text or lang(sample_text) != "en"
            for sample_text in memory_samples
        ):
            continue
        sample_shingles = [shingles(sample_text) for sample_text in memory_samples]
        if any(
            not sample_signature or len(sample_signature & word_ngrams) > 0.35 * len(sample_signature)
            for sample_signature in sample_shingles
        ):
            continue
        accepted.add(source_triple["prompt_id"])
        seen_ids.update(text_hashes)
        for sample_index, sample_text in enumerate(memory_samples):
            document_rows.append(
                dict(
                    id=f"beemo-{source_triple['id']}-{sample_index}",
                    source_document_id=source_triple["prompt_id"],
                    source="beemo",
                    lang="en",
                    label=int(sample_index != 0),
                    split="external",
                    domain=source_triple["category"],
                    text=sample_text,
                    text_hash=sha(sample_text),
                    generator=source_triple["model"] if sample_index else "human",
                    pair_model=source_triple["model"],
                    generation_type=["human", "raw", "expert"][sample_index],
                )
            )
    print("beemo", len(document_rows), len(accepted))
    write(processed_dir / "beemo.jsonl", document_rows)
    write(
        "data/manifests/beemo.jsonl",
        [
            {
                sample_index: field_value
                for sample_index, field_value in document_record.items()
                if sample_index != "text"
            }
            for document_record in document_rows
        ],
    )


if __name__ == "__main__":
    web()
    if (processed_dir / "gpu_pairs.jsonl").exists():
        beemo()
