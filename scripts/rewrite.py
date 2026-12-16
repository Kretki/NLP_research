import argparse
import os
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from detector.data import read, write
from scripts.corpus import dataset_dir, generated_dir, model_names, training_config


def prompt(document_record, prompt_index):
    if document_record["lang"] == "ru":
        rewrite_instruction = [
            "Напиши статью на основе исходных сведений для городского сайта. Начни с другой детали.",
            "Перескажи материал своими словами. Сохрани манеру автора и точку зрения.",
            "Перепиши текст как заметку для обычного читателя, с естественным ритмом и живыми деталями.",
            "Подготовь альтернативную версию этой страницы, изменив порядок аргументов.",
        ][prompt_index % 4]
        if document_record["split"] == "test":
            rewrite_instruction = "Представь, что это черновик. Создай его новую редакцию для публикации на веб-сайте, сохранив голос автора."
        return (
            rewrite_instruction
            + " Не копируй предложения. Сохрани факты и объём. Верни только текст на русском без заголовков, пояснений или разметки.\n\n"
            + document_record["text"]
        )
    rewrite_instruction = [
        "Make this a new blog post for the same audience. Keep the narrator's perspective.",
        "Write an alternative article based on these notes. Use an engaging yet concrete opening.",
        "Rephrase the material naturally in a conversational voice, retaining the original viewpoint.",
        "Produce a new web article about the subject, presenting the details in another order.",
    ][prompt_index % 4]
    if document_record["split"] == "test":
        rewrite_instruction = "Edit this draft for publication by rewriting all sentences, matching the author's voice and register."
    return (
        rewrite_instruction
        + " Keep the facts and length. Avoid copying any sentences. Provide only the new English body text, no markup, heading or explanation.\n\n"
        + document_record["text"]
    )


def run(selection_key, max_count):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model_name = model_names[selection_key]
    model_path = "models/base/" + model_name
    random_seed_value = training_config["seed"]
    start_time = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    language_model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            use_safetensors=True,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
    )
    print(model_name, torch.cuda.get_device_name(), round(time.monotonic() - start_time, 2), flush=True)
    document_rows = sorted(
        (
            document_record
            for document_record in read(dataset_dir / "originals.jsonl")
            if document_record["assigned"] == model_name
        ),
        key=lambda document_record: (document_record["lang"], len(document_record["text"])),
    )
    batch_size = 16 if selection_key == "test" else 32
    for batch_start in range(0, min(len(document_rows), max_count * batch_size), batch_size):
        output_path = generated_dir / f"{selection_key}-{batch_start:04d}.jsonl"
        batch_records = document_rows[batch_start : batch_start + batch_size]
        prompt_texts = [
            tokenizer.apply_chat_template(
                [dict(role="user", content=prompt(document_record, item_index))],
                tokenize=False,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            for item_index, document_record in enumerate(batch_records)
        ]
        if output_path.exists():
            assert [
                (document_record["parent_id"], document_record["prompt"])
                for document_record in read(output_path)
            ] == list(
                zip(
                    [document_record["id"] for document_record in batch_records],
                    prompt_texts,
                    strict=True,
                )
            )
            continue
        batch_start_time = time.monotonic()
        model_inputs = tokenizer(
            prompt_texts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        parameters = dict(
            max_new_tokens=min(456, model_inputs.input_ids.shape[1] + 52),
            temperature=[0.75, 0.88, 0.8][batch_start // 32 % 3],
            top_p=0.94,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        torch.manual_seed(random_seed_value + batch_start)
        with torch.inference_mode():
            generated_ids = language_model.generate(**model_inputs, **parameters)[
                :, model_inputs.input_ids.shape[1] :
            ]
        answer_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        write(
            output_path,
            [
                dict(
                    parent_id=document_record["id"],
                    generator=model_name,
                    seed=random_seed_value + batch_start,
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
            selection_key,
            batch_start,
            len(batch_records),
            round(time.monotonic() - batch_start_time, 2),
            int((generated_ids != tokenizer.pad_token_id).sum()),
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("group", choices=list(model_names))
    argument_parser.add_argument("--limit", type=int, default=200)
    arguments = argument_parser.parse_args()
    run(arguments.group, arguments.limit)
