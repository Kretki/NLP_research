"""One fixed seed per independent batch. Retain raw responses for inspection and replay."""

import argparse
import os
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from detector.data import read, write
from scripts.corpus import CFG, MODELS, B, D


def prompt(r, j):
    if r["lang"] == "ru":
        task = [
            "Напиши статью на основе исходных сведений для городского сайта. Начни с другой детали.",
            "Перескажи материал своими словами. Сохрани манеру автора и точку зрения.",
            "Перепиши текст как заметку для обычного читателя, с естественным ритмом и живыми деталями.",
            "Подготовь альтернативную версию этой страницы, изменив порядок аргументов.",
        ][j % 4]
        if r["split"] == "test":
            task = "Представь, что это черновик. Создай его новую редакцию для публикации на веб-сайте, сохранив голос автора."
        return (
            task
            + " Не копируй предложения. Сохрани факты и объём. Верни только текст на русском без заголовков, пояснений или разметки.\n\n"
            + r["text"]
        )
    task = [
        "Make this a new blog post for the same audience. Keep the narrator's perspective.",
        "Write an alternative article based on these notes. Use an engaging yet concrete opening.",
        "Rephrase the material naturally in a conversational voice, retaining the original viewpoint.",
        "Produce a new web article about the subject, presenting the details in another order.",
    ][j % 4]
    if r["split"] == "test":
        task = "Edit this draft for publication by rewriting all sentences, matching the author's voice and register."
    return (
        task
        + " Keep the facts and length. Avoid copying any sentences. Provide only the new English body text, no markup, heading or explanation.\n\n"
        + r["text"]
    )


def run(which, limit):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    name = MODELS[which]
    path = "models/base/" + name
    seed = CFG["seed"]
    start = time.monotonic()
    t = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    m = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            use_safetensors=True,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
    )
    print(name, torch.cuda.get_device_name(), round(time.monotonic() - start, 2), flush=True)
    rows = sorted(
        (r for r in read(D / "originals.jsonl") if r["assigned"] == name),
        key=lambda r: (r["lang"], len(r["text"])),
    )
    batch_size = 16 if which == "test" else 32
    for i in range(0, min(len(rows), limit * batch_size), batch_size):
        file = B / f"{which}-{i:04d}.jsonl"
        batch = rows[i : i + batch_size]
        prompts = [
            t.apply_chat_template(
                [dict(role="user", content=prompt(r, j))],
                tokenize=False,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            for j, r in enumerate(batch)
        ]
        if file.exists():
            assert [(r["parent_id"], r["prompt"]) for r in read(file)] == list(
                zip([r["id"] for r in batch], prompts, strict=True)
            )
            continue
        tic = time.monotonic()
        x = t(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        params = dict(
            max_new_tokens=min(456, x.input_ids.shape[1] + 52),
            temperature=[0.75, 0.88, 0.8][i // 32 % 3],
            top_p=0.94,
            do_sample=True,
            pad_token_id=t.pad_token_id,
        )
        torch.manual_seed(seed + i)
        with torch.inference_mode():
            ids = m.generate(**x, **params)[:, x.input_ids.shape[1] :]
        answers = t.batch_decode(ids, skip_special_tokens=True)
        write(
            file,
            [
                dict(
                    parent_id=r["id"],
                    generator=name,
                    seed=seed + i,
                    prompt=p,
                    raw=y,
                    generation_parameters=params,
                )
                for r, p, y in zip(batch, prompts, answers, strict=True)
            ],
        )
        print(
            which,
            i,
            len(batch),
            round(time.monotonic() - tic, 2),
            int((ids != t.pad_token_id).sum()),
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=list(MODELS))
    p.add_argument("--limit", type=int, default=200)
    a = p.parse_args()
    run(a.group, a.limit)
