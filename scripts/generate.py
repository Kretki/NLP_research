import argparse
import resource
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from detector.data import (
    generated_dir,
    granite_model,
    processed_dir,
    pythia_model,
    qwen_instruct_model,
    qwen_small_model,
    random_seed,
    read,
    run_config,
    write,
)

rewrite_prompts = {
    "rewrite": (
        "Rewrite this passage in your own words, preserving the facts, viewpoint and length.",
        "Перепиши этот отрывок своими словами, сохранив факты, точку зрения и объём.",
    ),
    "style": (
        "Rephrase the passage naturally in the same style. Keep all details.",
        "Перефразируй абзац в том же стиле. Сохрани детали.",
    ),
    "retell": (
        "Retell the following passage in three or four sentences for a general reader.",
        "Перескажи отрывок в трёх-четырёх предложениях для широкой аудитории.",
    ),
    "topic": (
        "Write a short web article of 75 words about the following topic.",
        "Напиши короткую статью для сайта на 55 слов по следующей теме.",
    ),
    "edit": (
        "Lightly copyedit the passage, changing only a few words.",
        "Внеси в отрывок лёгкую правку, меняя лишь несколько слов.",
    ),
    "paraphrase": (
        "Paraphrase in a different style, preserving the meaning.",
        "Изложи другими словами в другом стиле, сохранив смысл.",
    ),
}


def make_prompt(tokenizer, document_record, data_kind):
    document_text = document_record["text"]
    if data_kind == "continuation":
        return " ".join(document_text.split()[:14])
    russian_rows = int(document_record["lang"] == "ru")
    if data_kind == "topic":
        document_text = document_text.split(". ")[0][:160]
    instruct_model = rewrite_prompts[data_kind][russian_rows] + (
        " Выведи только итоговый текст на русском без заголовка и пояснений."
        if russian_rows
        else " Return only the English passage without headings or commentary."
    )
    messages = [
        dict(
            role="system",
            content="You are a professional writer. Output a single paragraph, plain text. No markdown.",
        ),
        dict(role="user", content=instruct_model + "\n\n" + document_text.replace("<|", "< |")),
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def load(model_name, quantize_weights):
    file_path = "models/base/" + model_name
    tokenizer = AutoTokenizer.from_pretrained(file_path, padding_side="left", local_files_only=True)
    language_model = AutoModelForCausalLM.from_pretrained(
        file_path, dtype=torch.float32, local_files_only=True
    ).eval()
    if quantize_weights:
        torch.ao.quantization.quantize_dynamic(
            language_model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
    return tokenizer, language_model


@torch.inference_mode()
def run():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "model", choices=[granite_model, qwen_small_model, qwen_instruct_model, pythia_model]
    )
    argument_parser.add_argument(
        "--mode", choices=["main", "extra", "paraphrase", "edit"], default="main"
    )
    argument_parser.add_argument("--batches", type=int, default=100)
    argument_parser.add_argument("--batch", type=int, default=run_config["batch"])
    argument_parser.add_argument("--quant", action="store_true")
    arguments = argument_parser.parse_args()
    document_rows = list(read(processed_dir / "originals.jsonl"))
    if arguments.model == pythia_model:
        document_rows = [
            document_record for document_record in document_rows if document_record["lang"] == "en"
        ]
    if arguments.model == granite_model:
        document_rows = [
            document_record
            for document_record in document_rows
            if document_record["lang"] == "en" and document_record["split"] == "test"
        ]
    if arguments.mode == "paraphrase":
        document_rows = [
            document_record
            for document_record in read(processed_dir / "pairs.jsonl")
            if document_record["generator"] == qwen_small_model
            and document_record["split"] != "train"
            and document_record["mode"] == "main"
        ]
    if arguments.mode == "edit":
        document_rows = [
            document_record for document_record in document_rows if document_record["split"] != "train"
        ]
    model_name = arguments.model + "-" + arguments.mode
    initial_value = time.monotonic()
    tokenizer, language_model = load(arguments.model, arguments.quant)
    loading_seconds = time.monotonic() - initial_value
    print(model_name, "load", loading_seconds, flush=True)
    for batch_start in range(
        0, min(len(document_rows), arguments.batch * arguments.batches), arguments.batch
    ):
        file_path = generated_dir / f"{model_name}-{batch_start:04d}.jsonl"
        if file_path.exists():
            continue
        text_chunk = document_rows[batch_start : batch_start + arguments.batch]
        sample_kinds = [
            (
                "continuation"
                if arguments.model == pythia_model
                else arguments.mode
                if arguments.mode in ("paraphrase", "edit")
                else ("retell", "rewrite", "topic", "style")[column_index % 4]
                if arguments.mode == "extra"
                else ("rewrite", "style", "rewrite", "retell", "style")[column_index % 5]
            )
            for column_index in range(batch_start, batch_start + len(text_chunk))
        ]
        prompt_texts = [
            make_prompt(tokenizer, document_record, transformation_kind)
            for document_record, transformation_kind in zip(text_chunk, sample_kinds)
        ]
        start_time = time.monotonic()
        model_inputs = tokenizer(
            prompt_texts, return_tensors="pt", padding=True, add_special_tokens=False
        )
        parameters = dict(
            max_new_tokens=132 if arguments.model != pythia_model else 96,
            do_sample=True,
            temperature=(0.7, 0.88, 0.79)[(batch_start // arguments.batch) % 3],
            top_p=0.93,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.pad_token_id,
        )
        torch.manual_seed(random_seed + batch_start)
        token_time = time.monotonic() - start_time
        generated_tokens = language_model.generate(**model_inputs, **parameters)[
            :, model_inputs.input_ids.size(1) :
        ]
        answer_texts = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        elapsed_seconds = time.monotonic() - start_time
        statistics = dict(
            load_s=loading_seconds,
            batch_s=elapsed_seconds,
            tokenize_s=token_time,
            batch=len(text_chunk),
            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            tokens=int((generated_tokens != tokenizer.pad_token_id).sum()),
        )
        write(
            file_path,
            [
                dict(
                    id=document_record["id"],
                    generator=arguments.model,
                    generation_type=transformation_kind,
                    prompt=prompt_text,
                    raw=generated_text,
                    mode=arguments.mode,
                    generation_parameters=dict(
                        **parameters, seed=random_seed + batch_start, int8=arguments.quant
                    ),
                    stats=statistics,
                )
                for document_record, transformation_kind, prompt_text, generated_text in zip(
                    text_chunk, sample_kinds, prompt_texts, answer_texts
                )
            ],
        )
        print(batch_start, statistics, answer_texts[0][:130], flush=True)


if __name__ == "__main__":
    run()
