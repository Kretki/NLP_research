"""Отложенная русскоязычная выборка."""

import argparse
import re
from difflib import SequenceMatcher

import pyarrow.parquet as pq

from detector.data import (
    clean,
    domain,
    lang,
    processed_dir,
    random_seed,
    raw_data_dir,
    read,
    record,
    sha,
    shingles,
    write,
)
from scripts.assemble import audit, prose

originals_path = processed_dir / "ru_originals.jsonl"
generation_dir = raw_data_dir / "ru_generated"
generator_name = "Qwen3-4B"


def previous():
    return [
        document_record
        for source_name in ["pairs", "gpu_pairs", "web", "fresh_web"]
        for document_record in read(processed_dir / (source_name + ".jsonl"))
    ]


def prepare():
    document_rows = previous()
    occupied = {domain(document_record["source_url"]) for document_record in document_rows}
    seen_ids = set().union(*(shingles(document_record["text"]) for document_record in document_rows))
    chosen_rows = []
    parquet_file = pq.ParquetFile(next((raw_data_dir / "fw2").rglob("*.parquet")))
    for row_index, source_record in enumerate(parquet_file.read().to_pylist()):
        if not "2017" <= source_record["date"] < "2020" or source_record["language_score"] < 0.97:
            continue
        site_domain = domain(source_record["url"])
        if not site_domain or site_domain in occupied or "wiki" in site_domain:
            continue
        document_text = prose(source_record["text"])
        if (
            not 520 < len(document_text) < 970
            or not document_text.endswith((".", "!", "?"))
            or lang(document_text) != "ru"
            or not clean(document_text)
            or len(re.findall(r"[.!?] ", document_text)) < 4
        ):
            continue
        if re.search(
            r"(?i)купить|доставк|корзин|заявк|зарегистр|комментари|подробн|читать далее|каталог|интернет-магазин|оплата|скачать|отзывы|прода[ём]|^[^а-яА-Я]*\d",
            document_text,
        ):
            continue
        text_shingles = shingles(document_text)
        if not text_shingles or len(text_shingles & seen_ids) > 0.15 * len(text_shingles):
            continue
        occupied.add(site_domain)
        seen_ids.update(text_shingles)
        data_item = record(
            "fineweb-2/rus_Cyrl",
            row_index,
            source_record["url"],
            document_text,
            "ru_new",
            source_record["date"],
        )
        data_item.update(warc_id=source_record["id"], dump=source_record["dump"])
        chosen_rows.append(data_item)
    selected = sorted(
        chosen_rows, key=lambda document_record: sha(str(random_seed) + document_record["id"])
    )[:128]
    assert len(selected) == 128
    write(originals_path, selected)
    print("Selected", len(selected), "of", len(chosen_rows))


def generate():
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    generation_dir.mkdir(exist_ok=True)
    model_path = "models/base/" + generator_name
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    prediction_model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            use_kernels=False,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
    )
    document_rows = sorted(
        read(originals_path), key=lambda document_record: len(document_record["text"])
    )
    for batch_start in range(0, len(document_rows), 32):
        output_path = generation_dir / f"{batch_start:04d}.jsonl"
        batch_records = document_rows[batch_start : batch_start + 32]
        if output_path.exists():
            assert [document_record["parent_id"] for document_record in read(output_path)] == [
                document_record["id"] for document_record in batch_records
            ]
            continue
        start_time = time.monotonic()
        prompt_texts = []
        for item_index, document_record in enumerate(batch_records):
            generation_prompt = [
                "Напиши новую версию для публикации на том же сайте. Сохрани стиль и объём.",
                "Полностью перепиши фрагмент для широкой аудитории. Сохрани длину и точку зрения автора.",
                "Изложи этот текст по-другому, не меняя стиль, смысл и длину.",
            ][item_index % 3]
            generation_prompt += (
                " Замени начало, лексику и синтаксис каждого предложения. Не добавляй факты. Выведи только новый текст на русском, без пояснений и заголовка.\n\n"
                + document_record["text"]
            )
            prompt_texts.append(
                tokenizer.apply_chat_template(
                    [dict(role="user", content=generation_prompt)],
                    tokenize=False,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
            )
        model_inputs = tokenizer(
            prompt_texts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        parameters = dict(
            max_new_tokens=365,
            do_sample=True,
            temperature=[0.75, 0.85][(batch_start // 32) % 2],
            top_p=0.93,
            pad_token_id=tokenizer.pad_token_id,
        )
        torch.manual_seed(random_seed + batch_start)
        with torch.inference_mode():
            generated_ids = prediction_model.generate(**model_inputs, **parameters)[
                :, model_inputs["input_ids"].shape[1] :
            ]
        answer_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        write(
            output_path,
            [
                dict(
                    parent_id=document_record["id"],
                    generator=generator_name,
                    seed=random_seed + batch_start,
                    prompt=prompt_text,
                    raw=generated_text,
                    generation_parameters=parameters,
                )
                for document_record, prompt_text, generated_text in zip(
                    batch_records, prompt_texts, answer_texts, strict=True
                )
            ],
        )
        print(
            batch_start,
            time.monotonic() - start_time,
            int((generated_ids != tokenizer.pad_token_id).sum()),
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )


def build():
    original_text = {document_record["id"]: document_record for document_record in read(originals_path)}
    output_rows = []
    seen_ids = {sha(document_record["text"].casefold()) for document_record in original_text.values()}
    for file_path in sorted(generation_dir.glob("*.jsonl")):
        for generated_record in read(file_path):
            document_record = original_text[generated_record["parent_id"]]
            cleaned_text = prose(generated_record["raw"])
            if (
                not 0.65 <= len(cleaned_text) / len(document_record["text"]) <= 1.45
                or lang(cleaned_text) != "ru"
                or not cleaned_text.endswith((".", "?", "!", "»"))
            ):
                continue
            if (
                re.search(
                    r"(?i)^вот |^(конечно|новая версия|переписанный)|не могу|исходный текст|<\||</?think|\ufffd|[一-龥]",
                    cleaned_text,
                )
                or sha(cleaned_text.casefold()) in seen_ids
            ):
                continue
            similarity_score = SequenceMatcher(
                None,
                document_record["text"].lower().split(),
                cleaned_text.lower().split(),
                autojunk=False,
            ).ratio()
            if similarity_score > 0.85 or len(shingles(cleaned_text)) < 0.87 * (
                len(cleaned_text.split()) - 3
            ):
                continue
            child_node = dict(
                document_record,
                id=sha(generator_name + document_record["id"])[:18],
                label=1,
                text=cleaned_text,
                text_hash=sha(cleaned_text),
                length_chars=len(cleaned_text),
                generator=generator_name,
                generator_family="Qwen",
                generation_type="rewrite",
                generation_parameters=generated_record["generation_parameters"],
                prompt_id=sha(generated_record["prompt"]),
                provenance=str(file_path),
                label_confidence="controlled",
                parent_id=document_record["id"],
                similarity=round(similarity_score, 4),
            )
            seen_ids.add(sha(cleaned_text.casefold()))
            output_rows.extend([document_record, child_node])
    assert len(output_rows) > 0
    audit(output_rows + previous())
    write(processed_dir / "ru_pairs.jsonl", output_rows)
    write(
        "data/manifests/ru_pairs.jsonl",
        [
            {
                field_name: field_value
                for field_name, field_value in document_record.items()
                if field_name != "text"
            }
            for document_record in output_rows
        ],
    )
    print("accepted", len(output_rows) // 2)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("action", choices=["prepare", "generate", "build"])
    arguments = argument_parser.parse_args()
    {"prepare": prepare, "generate": generate, "build": build}[arguments.action]()
