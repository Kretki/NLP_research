import re
from pathlib import Path

from detector.data import domain, norm, raw_data_dir, read, record, sha, shingles, write
from detector.web import extract, topic
from scripts.corpus import dataset_dir, manifest_dir, previous

# Нумерация строк с нуля, правая граница исключена.
passage_locations = {
    4: (11, 28, 10, "Written by ChatGPT", "ChatGPT"),
    9: (1, 9, 0, "composed by Claude", "Claude"),
    11: (1, 30, 0, "completely written by Claude", "Claude"),
    12: (1, 19, 0, "written by Claude", "Claude"),
    13: (1, 22, 0, "written by Claude Code", "Claude"),
    16: (95, 109, 94, "written by ChatGPT", "ChatGPT"),
    17: (6, 12, 3, "what ChatGPT came up with", "ChatGPT"),
    3: (6, 12, 51, "minor amendments", "ChatGPT"),
    10: (0, 16, 37, "first draft of this post was written by Claude", "Claude"),
}
skipped_indices = {
    2,
    5,
    6,
    11,
    15,
    19,
    22,
    24,
    26,
    29,
    30,
    31,
    32,
    33,
    34,
    37,
    39,
    40,
    43,
    52,
    55,
    58,
    60,
    62,
    66,
    68,
    69,
    71,
    72,
    73,
    75,
    79,
    81,
    83,
    84,
    86,
    88,
    91,
    94,
    98,
    101,
    103,
    106,
    107,
    108,
    116,
    118,
    120,
    122,
    124,
    125,
    129,
}


def build():
    page_urls = Path("configs/holdout_urls.txt").read_text().splitlines()
    all_rows = list(read(dataset_dir / "originals.jsonl")) + list(previous())
    used_ids = {domain(source_record["source_url"]) for source_record in all_rows}
    known_groups = set().union(*(shingles(source_record["text"]) for source_record in all_rows))
    output_rows = []
    for item_index, document_record in enumerate(
        source_record
        for source_record in all_rows
        if source_record["split"] == "test_human" and source_record["lang"] == "en"
    ):
        if item_index >= 130 or item_index in skipped_indices:
            continue
        output_rows.append(
            dict(
                document_record,
                topic=topic(document_record["text"]),
                archive="https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00000-of-01024.json.gz#row="
                + str(document_record["row"]),
            )
        )
    for row_index, (
        passage_start,
        passage_end,
        evaluation_data,
        evidence_text,
        prediction_model,
    ) in passage_locations.items():
        page_url = page_urls[row_index]
        html_content = (raw_data_dir / (sha(page_url) + ".html")).read_text()
        text_lines = extract(html_content).splitlines()
        assert (
            evidence_text in text_lines[evaluation_data]
            and not passage_start <= evaluation_data < passage_end
        )
        extracted_text = norm(" ".join(text_lines[passage_start:passage_end]))
        assert not re.search(
            r"(?i)written by (?:chatgpt|claude)|composed by claude|https?://", extracted_text
        )
        assert len(extracted_text) > 400 and len(shingles(extracted_text) & known_groups) < 0.20 * len(
            shingles(extracted_text)
        )
        assert domain(page_url) not in used_ids
        used_ids.add(domain(page_url))
        known_groups.update(shingles(extracted_text))
        confidence_level = "Silver" if row_index in (3, 10) else "Gold"
        document_record = record("published", row_index, page_url, extracted_text, "test_web")
        document_record.update(
            label=1,
            generator=prediction_model,
            generator_family=prediction_model,
            generation_type="published",
            label_confidence=confidence_level,
            provenance="article-specific disclosure",
            evidence=evidence_text,
            evidence_line=evaluation_data,
            body_range=[passage_start, passage_end],
            html_sha256=sha(html_content),
            topic=topic(extracted_text),
        )
        output_rows.append(document_record)
        print(row_index, confidence_level, len(extracted_text))
    print("archived controls", sum(not source_record["label"] for source_record in output_rows))
    write(dataset_dir / "web.jsonl", output_rows)
    write(
        manifest_dir / "web.jsonl",
        [
            {
                field_name: field_value
                for field_name, field_value in source_record.items()
                if field_name != "text"
            }
            for source_record in output_rows
        ],
    )


if __name__ == "__main__":
    build()
