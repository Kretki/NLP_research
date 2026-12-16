import argparse
import collections
import re
from difflib import SequenceMatcher

from detector.data import lang, read, sha, shingles, write
from scripts.assemble import prose
from scripts.corpus import dataset_dir, generated_dir, manifest_dir, previous


def quality(generated_record, document_record):
    cleaned_text = prose(re.sub(r"<think>.*?</think>", "", generated_record["raw"], flags=re.S | re.I))
    if not cleaned_text or not 0.63 <= len(cleaned_text) / len(document_record["text"]) <= 1.50:
        return "length", None
    if (
        not cleaned_text.endswith((".", "?", "!", "»", '"', "”"))
        or "\ufffd" in cleaned_text
        or lang(cleaned_text) != document_record["lang"]
    ):
        return "format", None
    if re.search(
        r"(?i)^(вот |конечно|новая версия|переписанный|sure[,!. ]|certainly|here('s| is| are)|sorry|i cannot|as an ai)|не могу|исходный текст|<\||</?think|\[INST\]|[一-龥]|\x60{3}|rewritten (version|text|passage)|provided text|https?://",
        cleaned_text,
    ):
        return "boilerplate", None
    similarity_score = SequenceMatcher(
        None, document_record["text"].lower().split(), cleaned_text.lower().split(), autojunk=False
    ).ratio()
    if similarity_score > 0.85:
        return "copy", None
    if len(shingles(cleaned_text)) < 0.84 * (len(cleaned_text.split()) - 3):
        return "repeat", None
    assert generated_record["generator"] == document_record["assigned"]
    model_family = {"Qwen3-4B": "Qwen", "SmolLM3-3B": "SmolLM", "Phi-4-mini-instruct": "Phi"}[
        document_record["assigned"]
    ]
    return "accept", dict(
        document_record,
        id=sha(document_record["id"] + document_record["assigned"])[:18],
        text=cleaned_text,
        text_hash=sha(cleaned_text),
        length_chars=len(cleaned_text),
        label=1,
        generator=document_record["assigned"],
        generator_family=model_family,
        generation_type="rewrite",
        generation_parameters=generated_record["generation_parameters"],
        provenance="local/detector",
        label_confidence="controlled",
        parent_id=document_record["id"],
        prompt_id=sha(generated_record["prompt"]),
        similarity=round(similarity_score, 4),
    )


def build(run_mode):
    raw_records = list(read(dataset_dir / "originals.jsonl"))
    parent_records = {
        candidate_record["id"]: candidate_record
        for candidate_record in raw_records
        if candidate_record["assigned"]
    }
    frequency_counts = collections.Counter()
    completed_ids = set()
    output_rows = [
        candidate_record for candidate_record in raw_records if candidate_record["assigned"] is None
    ]
    seen_hashes = {sha(candidate_record["text"].casefold()) for candidate_record in raw_records}
    for file_path in sorted(generated_dir.glob("*.jsonl")):
        for generated_record in read(file_path):
            human_source = parent_records[generated_record["parent_id"]]
            assert human_source["id"] not in completed_ids
            completed_ids.add(human_source["id"])
            rejection_reason, quality_check = quality(generated_record, human_source)
            if quality_check is not None:
                lookup_key = sha(quality_check["text"].casefold())
                if lookup_key in seen_hashes:
                    rejection_reason = "duplicate"
                else:
                    quality_check["provenance"] = str(file_path)
                    output_rows.extend([human_source, quality_check])
                    seen_hashes.add(lookup_key)
            frequency_counts[(human_source["lang"], human_source["split"], rejection_reason)] += 1
    print(len(completed_ids), "of", len(parent_records), sorted(frequency_counts.items()), flush=True)
    if run_mode == "pilot":
        return
    if run_mode == "train":
        assert all(
            candidate_record["id"] in completed_ids
            for candidate_record in parent_records.values()
            if candidate_record["split"] != "test"
        )
        output_rows = [
            candidate_record
            for candidate_record in output_rows
            if not candidate_record["split"].startswith("test")
        ]
    else:
        assert set(parent_records) == completed_ids
    # Сравнение четырёхграмм между группами.
    previous_value = list(previous())
    text_hashes = {sha(candidate_record["text"].casefold()) for candidate_record in previous_value}
    inverted = collections.defaultdict(list)
    group_sizes = {}

    def index(document_record):
        signature = shingles(document_record["text"])
        for word_shingle in signature:
            inverted[word_shingle].append(document_record["id"])
        group_sizes[document_record["id"]] = (document_record["source_document_id"], len(signature))

    for candidate_record in {
        generated_record["id"]: generated_record for generated_record in previous_value
    }.values():
        index(candidate_record)
    for candidate_record in output_rows:
        lookup_key = sha(candidate_record["text"].casefold())
        assert lookup_key not in text_hashes
        text_hashes.add(lookup_key)
        signature = shingles(candidate_record["text"])
        match_count = collections.Counter(
            matching_id for word_shingle in signature for matching_id in inverted.get(word_shingle, ())
        )
        for matching_id, overlap_count in match_count.items():
            parent_record, text_length = group_sizes[matching_id]
            if parent_record != candidate_record["source_document_id"] and overlap_count > 0.5 * min(
                len(signature), text_length
            ):
                raise ValueError(f"Найдены близкие копии {matching_id} и {candidate_record['id']}")
        index(candidate_record)
    assert len({candidate_record["id"] for candidate_record in output_rows}) == len(output_rows)
    if run_mode == "final" and (dataset_dir / "train.jsonl").exists():
        assert [
            generated_record
            for generated_record in output_rows
            if not generated_record["split"].startswith("test")
        ] == list(read(dataset_dir / "train.jsonl"))
    write(dataset_dir / (run_mode + ".jsonl"), output_rows)
    write(
        manifest_dir / (run_mode + ".jsonl"),
        [
            {
                matching_id: field_value
                for matching_id, field_value in generated_record.items()
                if matching_id != "text"
            }
            for generated_record in output_rows
        ],
    )
    print("verified", len(output_rows), flush=True)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("mode", choices=["pilot", "train", "final"])
    build(argument_parser.parse_args().mode)
