import argparse
import collections
import re
from difflib import SequenceMatcher

from detector.data import (
    excerpt,
    generated_dir,
    granite_model,
    lang,
    norm,
    processed_dir,
    pythia_model,
    qwen_instruct_model,
    qwen_small_model,
    read,
    sha,
    shingles,
    write,
)


def prose(document_text):
    return norm(re.sub(r"(?m)^\s*(?:#{1,6}|[-*])\s+", "", document_text.replace("**", "")))


def clean_reply(response_record):
    cleaned_text = re.sub(r"<think>.*?</think>", "", response_record["raw"], flags=re.S | re.I).strip()
    if response_record["generator"] == pythia_model:
        cleaned_text = (
            response_record["prompt"]
            + (" " if response_record["raw"][:1].isspace() else "")
            + cleaned_text
        )
    cleaned_text = re.sub(
        r"^(?:\*\*)?(?:rewritten (?:passage|text)|rephrased passage|итоговый текст|переписанный текст|summary|пересказ):\**\s*",
        "",
        cleaned_text,
        flags=re.I,
    )
    return excerpt(prose(cleaned_text), 520)


def audit(document_rows):
    records_by_key = {}
    text_shingles = []
    conflicts = []
    for document_record in document_rows:
        for field_name in ("id", "source_url", "text_hash", "source_document_id", "topic_id"):
            lookup_key = (field_name, document_record[field_name])
            if (
                records_by_key.setdefault(lookup_key, document_record["split"])
                != document_record["split"]
            ):
                conflicts.append(lookup_key)
        signature = shingles(document_record["text"])
        for previous_value, other_rows in text_shingles:
            if previous_value["split"] == document_record["split"]:
                continue
            if len(signature & other_rows) > 0.55 * min(len(signature), len(other_rows)):
                conflicts.append((previous_value["id"], document_record["id"]))
        text_shingles.append((document_record, signature))
    if conflicts:
        raise ValueError(f"Конфликт разбиений. {conflicts[:10]}")
    return len(document_rows)


def build(partial_scores=False):
    originals = {
        document_record["id"]: document_record
        for document_record in read(processed_dir / "originals.jsonl")
    }
    seen_ids = set()
    for document_record in originals.values():
        document_text = prose(document_record["text"])
        document_record.update(
            text=document_text, text_hash=sha(document_text), length_chars=len(document_text)
        )
        seen_ids.add(sha(document_text.casefold()))
    positives = []
    rejected = []
    borderline = []
    parent_records = dict(originals)
    file_names = sorted(
        generated_dir.glob("*.jsonl"),
        key=lambda argument_parser: ("paraphrase" in argument_parser.name, argument_parser.name),
    )
    for file_path in file_names:
        for generated_record in read(file_path):
            human_source = parent_records[generated_record["id"]]
            document_text = clean_reply(generated_record)
            generator_name = generated_record["generator"]
            similarity_score = SequenceMatcher(
                None,
                human_source["text"].lower().split(),
                document_text.lower().split(),
                autojunk=False,
            ).ratio()
            document_record = dict(
                human_source,
                id=sha(generated_record["id"] + generator_name + generated_record["mode"])[:18],
                label=1,
                text=document_text,
                text_hash=sha(document_text),
                length_chars=len(document_text),
                generator=generator_name,
                generator_family={
                    qwen_small_model: "Qwen",
                    qwen_instruct_model: "Qwen",
                    granite_model: "Granite",
                    pythia_model: "Pythia",
                }[generator_name],
                generation_type=generated_record["generation_type"],
                generation_parameters=generated_record["generation_parameters"],
                prompt_id=sha(generated_record["prompt"]),
                parent_id=human_source["id"],
                provenance="local/" + file_path.name,
                label_confidence="controlled",
                similarity=round(similarity_score, 4),
                mode=generated_record["mode"],
            )
            rejection_reason = None
            if not 185 <= len(document_text) <= 520:
                rejection_reason = "length"
            elif lang(document_text) != human_source["lang"] or "\ufffd" in document_text:
                rejection_reason = "language/encoding"
            elif sha(document_text.casefold()) in seen_ids:
                rejection_reason = "duplicate"
            elif re.search(
                r"(?i)\b(?:as an ai|as a language model|my apologies|i cannot|i.m sorry|cannot produce|сохрани детали|выведи только|provided text|the (?:original )?passage|this text|the rewritten|rephrase|rewrite this|sure[,!]|here (?:is|are)|вот (?:текст|переписан|переработан)|без заголовка|в данном отрывке|данный текст|отрывок|не могу)\b|^вот (?:перефраз|перепис|переработ|измен|вариант|версия)|^certainly[.!,:]|<\||</?think|\[INST\]|https?://|\*\*|www\.",
                document_text,
            ):
                rejection_reason = "boilerplate"
            elif len(shingles(document_text)) < 0.82 * (len(document_text.split()) - 3):
                rejection_reason = "repetition"
            elif similarity_score > 0.82 or generated_record["mode"] == "edit":
                borderline.append(dict(document_record, label=None, label_confidence="ambiguous"))
                continue
            if rejection_reason:
                rejected.append(
                    dict(id=document_record["id"], reason=rejection_reason, generator=generator_name)
                )
                continue
            seen_ids.add(sha(document_text.casefold()))
            positives.append(document_record)
            parent_records[document_record["id"]] = document_record
    used_ids = {document_record["source_document_id"] for document_record in positives}
    document_rows = [
        document_record for document_record in originals.values() if document_record["id"] in used_ids
    ] + positives
    web_rows = list(read(processed_dir / "web.jsonl"))
    audit(document_rows + web_rows)
    assert not {document_record["domain"] for document_record in document_rows} & {
        document_record["domain"] for document_record in web_rows
    }
    print(
        "groups",
        len(used_ids),
        "counts",
        collections.Counter(
            (document_record["split"], document_record["generator"], document_record["lang"])
            for document_record in document_rows
        ),
    )
    print(
        "rejected",
        collections.Counter(document_record["reason"] for document_record in rejected),
        "borderline",
        len(borderline),
    )
    if partial_scores:
        write(processed_dir / "partial.jsonl", document_rows)
        return
    write(processed_dir / "pairs.jsonl", document_rows)
    write(processed_dir / "borderline.jsonl", borderline)
    write("results/rejected.jsonl", rejected)
    write(
        "data/manifests/pairs.jsonl",
        (
            {
                generator_name: field_value
                for generator_name, field_value in document_record.items()
                if generator_name != "text"
            }
            for document_record in document_rows
        ),
    )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--partial", action="store_true")
    build(argument_parser.parse_args().partial)
