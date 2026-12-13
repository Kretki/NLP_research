"""Resumable CPU generation. One atomic JSONL file per independent batch."""

import argparse
import resource
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from detector.data import CFG, GEN, IBM, PROC, PYTH, Q2, QW, SEED, read, write

PROMPTS = {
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


def make_prompt(tok, r, kind):
    text = r["text"]
    if kind == "continuation":
        return " ".join(text.split()[:14])
    ru = int(r["lang"] == "ru")
    if kind == "topic":
        text = text.split(". ")[0][:160]
    ins = PROMPTS[kind][ru] + (
        " Выведи только итоговый текст на русском без заголовка и пояснений."
        if ru
        else " Return only the English passage without headings or commentary."
    )
    messages = [
        dict(
            role="system",
            content="You are a professional writer. Output a single paragraph, plain text. No markdown.",
        ),
        dict(role="user", content=ins + "\n\n" + text.replace("<|", "< |")),
    ]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def load(name, quant):
    path = "models/base/" + name
    tok = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True).eval()
    if quant:
        torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    return tok, m


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=[IBM, QW, Q2, PYTH])
    p.add_argument("--mode", choices=["main", "extra", "paraphrase", "edit"], default="main")
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--batch", type=int, default=CFG["batch"])
    p.add_argument("--quant", action="store_true")
    a = p.parse_args()
    rows = list(read(PROC / "originals.jsonl"))
    if a.model == PYTH:
        rows = [r for r in rows if r["lang"] == "en"]
    if a.model == IBM:
        rows = [r for r in rows if r["lang"] == "en" and r["split"] == "test"]
    if a.mode == "paraphrase":
        rows = [
            r
            for r in read(PROC / "pairs.jsonl")
            if r["generator"] == QW and r["split"] != "train" and r["mode"] == "main"
        ]
    if a.mode == "edit":
        rows = [r for r in rows if r["split"] != "train"]
    name = a.model + "-" + a.mode
    before = time.monotonic()
    t, m = load(a.model, a.quant)
    load_s = time.monotonic() - before
    print(name, "load", load_s, flush=True)
    for i in range(0, min(len(rows), a.batch * a.batches), a.batch):
        path = GEN / f"{name}-{i:04d}.jsonl"
        if path.exists():
            continue
        chunk = rows[i : i + a.batch]
        kinds = [
            (
                "continuation"
                if a.model == PYTH
                else a.mode
                if a.mode in ("paraphrase", "edit")
                else ("retell", "rewrite", "topic", "style")[j % 4]
                if a.mode == "extra"
                else ("rewrite", "style", "rewrite", "retell", "style")[j % 5]
            )
            for j in range(i, i + len(chunk))
        ]
        prompts = [make_prompt(t, r, k) for r, k in zip(chunk, kinds)]
        start = time.monotonic()
        inputs = t(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        params = dict(
            max_new_tokens=132 if a.model != PYTH else 96,
            do_sample=True,
            temperature=(0.7, 0.88, 0.79)[(i // a.batch) % 3],
            top_p=0.93,
            repetition_penalty=1.08,
            pad_token_id=t.pad_token_id,
        )
        torch.manual_seed(SEED + i)
        token_time = time.monotonic() - start
        out = m.generate(**inputs, **params)[:, inputs.input_ids.size(1) :]
        answers = t.batch_decode(out, skip_special_tokens=True)
        dt = time.monotonic() - start
        stats = dict(
            load_s=load_s,
            batch_s=dt,
            tokenize_s=token_time,
            batch=len(chunk),
            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            tokens=int((out != t.pad_token_id).sum()),
        )
        write(
            path,
            [
                dict(
                    id=r["id"],
                    generator=a.model,
                    generation_type=k,
                    prompt=s,
                    raw=y,
                    mode=a.mode,
                    generation_parameters=dict(**params, seed=SEED + i, int8=a.quant),
                    stats=stats,
                )
                for r, k, s, y in zip(chunk, kinds, prompts, answers)
            ],
        )
        print(i, stats, answers[0][:130], flush=True)


if __name__ == "__main__":
    run()
