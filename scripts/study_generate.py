"""Локальная генерация с возобновлением."""

import argparse
import json
import re
import time
from collections import Counter

from detector.study import language
from scripts.study_data import dataset_dir, example, random_seed, read, results_dir, uid, write
from scripts.study_features import load

generation_dir = dataset_dir / "outputs"
generation_dir.mkdir(exist_ok=True)
model_names = {"ru": "Phi-4-mini-instruct", "en": "SmolLM3-3B", "test": "Qwen3-4B"}


def plan():
    document_rows = list(read(dataset_dir / "archive.jsonl"))
    keep_mask = set(json.loads((dataset_dir / "archive_keep.json").read_text()))
    prediction_score = load("archive", "control")[:, 0]
    task_names = []
    for language_code in ["ru", "en"]:

        def eligible(row_index, split_name):
            document_record = document_rows[row_index]
            return (
                document_record["part"] == split_name
                and document_record["id"] in keep_mask
                and document_record["lang"] == language_code
                and 1000 <= len(document_record["text"]) < 8000
            )

        training_indices = [
            source_index for source_index in range(len(document_rows)) if eligible(source_index, "fit")
        ]
        by_score = sorted(training_indices, key=lambda row_index: -prediction_score[row_index])
        hard_examples = by_score[:36]
        available = set(training_indices) - set(hard_examples)
        random_rows = []
        for source_index in hard_examples:

            def match_priority(candidate_index):
                return (
                    document_rows[source_index]["genre"] != document_rows[candidate_index]["genre"],
                    len(document_rows[source_index]["text"]) // 1000
                    != len(document_rows[candidate_index]["text"]) // 1000,
                    uid(document_rows[candidate_index]["id"] + "rnd"),
                )

            match_index = min(available, key=match_priority)
            random_rows.append(match_index)
            available.remove(match_index)
        for sampling_method, document_ids in [
            ("hard", hard_examples),
            ("random", random_rows),
            (
                "test",
                [
                    source_index
                    for source_index in range(len(document_rows))
                    if eligible(source_index, "locked")
                ][:30],
            ),
        ]:
            for sample_index, source_index in enumerate(document_ids):
                document_record = document_rows[source_index]
                extracted_text = " ".join(document_record["text"].split())
                stop_position = max(
                    [
                        sentence_boundary.end()
                        for sentence_boundary in re.finditer(r"[.!?](?=\s|$)", extracted_text[:1150])
                    ]
                    + [0]
                )
                document_text = (
                    extracted_text[:stop_position]
                    if stop_position >= 470
                    else extracted_text[:970].rsplit(" ", 1)[0]
                )
                task_names.append(
                    dict(
                        document_record,
                        text=document_text,
                        arm=sampling_method,
                        prompt_id=sample_index % 4 if sampling_method != "test" else 4,
                        model=model_names["test" if sampling_method == "test" else language_code],
                        mine_score=float(prediction_score[source_index])
                        if sampling_method != "test"
                        else None,
                    )
                )
    write(dataset_dir / "tasks.jsonl", task_names)


def prompt(document_record):
    if document_record["lang"] == "ru":
        extra_data = [
            "Сохрани авторский стиль.",
            "Измени структуру и порядок аргументов.",
            "Сохрани примерно тот же объём.",
            "Измени тон на разговорный.",
            "Сделай самостоятельную публикацию для сайта местной редакции.",
        ][document_record["prompt_id"]]
        return (
            "Основательно перепиши этот фрагмент на русском языке своими словами. "
            + extra_data
            + " Сохрани факты. Верни только готовый текст без предисловия и разметки.\n\n"
            + document_record["text"]
        )
    extra_data = [
        "Retain the original voice.",
        "Restructure the argument.",
        "Preserve the approximate length.",
        "Use a conversational tone.",
        "Make a standalone story for a community website.",
    ][document_record["prompt_id"]]
    return (
        "Rewrite the following passage extensively in English using new phrasing. "
        + extra_data
        + " Keep the facts. Output only body text, without a preamble or markup.\n\n"
        + document_record["text"]
    )


def generate(lookup_key, pilot_run=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = model_names[lookup_key]
    data_items = [
        task_record
        for task_record in read(dataset_dir / "tasks.jsonl")
        if task_record["model"] == model_name
    ]
    data_items.sort(
        key=lambda document_record: (document_record["prompt_id"], uid("task" + document_record["id"]))
    )
    if lookup_key == "test":
        data_items.sort(key=lambda document_record: document_record["lang"])
    else:
        data_items = sorted(data_items, key=lambda document_record: uid("perm" + document_record["id"]))
    file_path = "models/base/" + model_name
    tokenizer = AutoTokenizer.from_pretrained(file_path, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prediction_model = (
        AutoModelForCausalLM.from_pretrained(
            file_path,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
    )
    for batch_start in range(0, len(data_items), 16):
        if pilot_run and batch_start:
            break
        destination = generation_dir / f"{lookup_key}-{batch_start:03}.jsonl"
        batch_examples = data_items[batch_start : batch_start + 16]
        prompt_texts = [
            tokenizer.apply_chat_template(
                [dict(role="user", content=prompt(document_record))],
                enable_thinking=False,
                tokenize=False,
                add_generation_prompt=True,
            )
            for document_record in batch_examples
        ]
        if destination.exists():
            assert prompt_texts == [output_record["prompt"] for output_record in read(destination)]
            continue
        started_at = time.monotonic()
        model_inputs = tokenizer(
            prompt_texts, padding=True, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
        parameters = dict(
            max_new_tokens=440,
            temperature=[0.68, 0.82, 0.92][batch_start // 16 % 3],
            top_p=0.94,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        torch.manual_seed(random_seed + batch_start)
        with torch.inference_mode():
            generated_tokens = prediction_model.generate(**model_inputs, **parameters)[
                :, model_inputs.input_ids.shape[1] :
            ]
        decoded_texts = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        elapsed_seconds = time.monotonic() - started_at
        write(
            destination,
            [
                dict(
                    **document_record,
                    raw=document_text,
                    prompt=argument_parser,
                    params=parameters,
                    seed=random_seed + batch_start,
                    elapsed=elapsed_seconds,
                )
                for document_record, document_text, argument_parser in zip(
                    batch_examples, decoded_texts, prompt_texts
                )
            ],
        )
        print(
            lookup_key,
            batch_start,
            len(batch_examples),
            round(elapsed_seconds, 2),
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )


def quality(document_record):
    import difflib

    cleaned_text = re.sub(r"(?is)<think>.*?</think>", "", document_record["raw"]).strip(' \n"')

    def extract_words(input_text):
        return re.findall(r"\w+", input_text.casefold())

    original_words, generated_words = (
        extract_words(document_record["text"]),
        extract_words(cleaned_text),
    )
    lexical_similarity = difflib.SequenceMatcher(
        None, original_words, generated_words, autojunk=False
    ).ratio()
    detection_flags = []
    if not 0.48 < len(cleaned_text) / len(document_record["text"]) < 1.85:
        detection_flags.append("length")
    if lexical_similarity > 0.87:
        detection_flags.append("light")
    if language(cleaned_text) != document_record["lang"]:
        detection_flags.append("language")
    if re.search(
        r"(?i)^(sure|certainly|вот |конечно|переписанный|here.s|here is|извините)|<think>|as an ai|rewrite the following|не могу",
        cleaned_text,
    ):
        detection_flags.append("meta")
    if not re.search(r"[.!?…][»”’\'*)]*$", cleaned_text):
        detection_flags.append("end")
    if len(set(zip(generated_words, generated_words[1:], generated_words[2:]))) < 0.74 * len(
        generated_words
    ):
        detection_flags.append("repeat")
    return cleaned_text, lexical_similarity, detection_flags


def collect():
    source_records = []
    audit_results = []
    for output_path in sorted(generation_dir.glob("*.jsonl")):
        for document_record in read(output_path):
            cleaned_text, length_ratio, detection_flags = quality(document_record)
            audit_results.append(
                dict(
                    id=document_record["id"],
                    arm=document_record["arm"],
                    model=document_record["model"],
                    lang=document_record["lang"],
                    similarity=length_ratio,
                    n=len(document_record["text"]),
                    m=len(cleaned_text),
                    flags=",".join(detection_flags),
                    prompt=document_record["prompt_id"],
                    score=document_record["mine_score"],
                )
            )
            if not detection_flags:
                for row_index, document_text in enumerate([document_record["text"], cleaned_text]):
                    source_records.append(
                        example(
                            "own",
                            document_record["group"],
                            document_record["lang"],
                            document_text,
                            row_index,
                            document_record["model"] if row_index else "human",
                            "rewrite" if row_index else "original",
                            document_record["genre"],
                            document_record["part"],
                            arm=document_record["arm"],
                            prompt_id=document_record["prompt_id"],
                            similarity=length_ratio,
                            parent=document_record["id"],
                        )
                    )
    import pandas as pd

    pd.DataFrame(audit_results).to_csv(results_dir / "generation.csv", index=False)
    print(
        Counter(
            (audit_record["arm"], audit_record["lang"], audit_record["flags"])
            for audit_record in audit_results
        )
    )
    write(dataset_dir / "own.jsonl", source_records)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("tasks", nargs="+")
    argument_parser.add_argument("--pilot", action="store_true")
    arguments = argument_parser.parse_args()
    for task_name in arguments.tasks:
        if task_name == "plan":
            plan()
        elif task_name == "collect":
            collect()
        else:
            generate(task_name, arguments.pilot)
