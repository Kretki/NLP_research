"""Russian out-of-source control. This subset must never enter fitting."""

import argparse
import re
from difflib import SequenceMatcher

import pyarrow.parquet as pq

from detector.data import PROC, RAW, SEED, clean, domain, lang, read, record, sha, shingles, write
from scripts.assemble import audit, prose

ORIG = PROC / "ru_originals.jsonl"
GENERATED = RAW / "ru_generated"
MODEL = "Qwen3-4B"


def previous():
    return [
        r
        for source in ["pairs", "gpu_pairs", "web", "fresh_web"]
        for r in read(PROC / (source + ".jsonl"))
    ]


def prepare():
    rows = previous()
    occupied = {domain(r["source_url"]) for r in rows}
    seen = set().union(*(shingles(r["text"]) for r in rows))
    chosen = []
    file = pq.ParquetFile(next((RAW / "fw2").rglob("*.parquet")))
    for i, x in enumerate(file.read().to_pylist()):
        if not "2017" <= x["date"] < "2020" or x["language_score"] < 0.97:
            continue
        d = domain(x["url"])
        if not d or d in occupied or "wiki" in d:
            continue
        s = prose(x["text"])
        if (
            not 520 < len(s) < 970
            or not s.endswith((".", "!", "?"))
            or lang(s) != "ru"
            or not clean(s)
            or len(re.findall(r"[.!?] ", s)) < 4
        ):
            continue
        if re.search(
            r"(?i)купить|доставк|корзин|заявк|зарегистр|комментари|подробн|читать далее|каталог|интернет-магазин|оплата|скачать|отзывы|прода[ём]|^[^а-яА-Я]*\d",
            s,
        ):
            continue
        sig = shingles(s)
        if not sig or len(sig & seen) > 0.15 * len(sig):
            continue
        occupied.add(d)
        seen.update(sig)
        item = record("fineweb-2/rus_Cyrl", i, x["url"], s, "ru_new", x["date"])
        item.update(warc_id=x["id"], dump=x["dump"])
        chosen.append(item)
    selected = sorted(chosen, key=lambda r: sha(str(SEED) + r["id"]))[:128]
    assert len(selected) == 128
    write(ORIG, selected)
    print("Selected", len(selected), "of", len(chosen))


def generate():
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    GENERATED.mkdir(exist_ok=True)
    path = "models/base/" + MODEL
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            use_kernels=False,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
    )
    rows = sorted(read(ORIG), key=lambda r: len(r["text"]))
    for i in range(0, len(rows), 32):
        file = GENERATED / f"{i:04d}.jsonl"
        batch = rows[i : i + 32]
        if file.exists():
            assert [r["parent_id"] for r in read(file)] == [r["id"] for r in batch]
            continue
        start = time.monotonic()
        prompts = []
        for j, r in enumerate(batch):
            msg = [
                "Напиши новую версию для публикации на том же сайте. Сохрани стиль и объём.",
                "Полностью перепиши фрагмент для широкой аудитории. Сохрани длину и точку зрения автора.",
                "Изложи этот текст по-другому, не меняя стиль, смысл и длину.",
            ][j % 3]
            msg += (
                " Замени начало, лексику и синтаксис каждого предложения. Не добавляй факты. Выведи только новый текст на русском, без пояснений и заголовка.\n\n"
                + r["text"]
            )
            prompts.append(
                tok.apply_chat_template(
                    [dict(role="user", content=msg)],
                    tokenize=False,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
            )
        x = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        params = dict(
            max_new_tokens=365,
            do_sample=True,
            temperature=[0.75, 0.85][(i // 32) % 2],
            top_p=0.93,
            pad_token_id=tok.pad_token_id,
        )
        torch.manual_seed(SEED + i)
        with torch.inference_mode():
            ids = model.generate(**x, **params)[:, x["input_ids"].shape[1] :]
        answers = tok.batch_decode(ids, skip_special_tokens=True)
        write(
            file,
            [
                dict(
                    parent_id=r["id"],
                    generator=MODEL,
                    seed=SEED + i,
                    prompt=p,
                    raw=y,
                    generation_parameters=params,
                )
                for r, p, y in zip(batch, prompts, answers, strict=True)
            ],
        )
        print(
            i,
            time.monotonic() - start,
            int((ids != tok.pad_token_id).sum()),
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )


def build():
    orig = {r["id"]: r for r in read(ORIG)}
    out = []
    seen = {sha(r["text"].casefold()) for r in orig.values()}
    for file in sorted(GENERATED.glob("*.jsonl")):
        for x in read(file):
            r = orig[x["parent_id"]]
            s = prose(x["raw"])
            if (
                not 0.65 <= len(s) / len(r["text"]) <= 1.45
                or lang(s) != "ru"
                or not s.endswith((".", "?", "!", "»"))
            ):
                continue
            if (
                re.search(
                    r"(?i)^вот |^(конечно|новая версия|переписанный)|не могу|исходный текст|<\||</?think|\ufffd|[一-龥]",
                    s,
                )
                or sha(s.casefold()) in seen
            ):
                continue
            sim = SequenceMatcher(
                None, r["text"].lower().split(), s.lower().split(), autojunk=False
            ).ratio()
            if sim > 0.85 or len(shingles(s)) < 0.87 * (len(s.split()) - 3):
                continue
            child = dict(
                r,
                id=sha(MODEL + r["id"])[:18],
                label=1,
                text=s,
                text_hash=sha(s),
                length_chars=len(s),
                generator=MODEL,
                generator_family="Qwen",
                generation_type="rewrite",
                generation_parameters=x["generation_parameters"],
                prompt_id=sha(x["prompt"]),
                provenance=str(file),
                label_confidence="controlled",
                parent_id=r["id"],
                similarity=round(sim, 4),
            )
            seen.add(sha(s.casefold()))
            out.extend([r, child])
    assert len(out) > 0
    # fresh web and fresh Phi share some controls, both with split=fresh.
    audit(out + previous())
    write(PROC / "ru_pairs.jsonl", out)
    write("data/manifests/ru_pairs.jsonl", [{k: v for k, v in r.items() if k != "text"} for r in out])
    print("accepted", len(out) // 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "generate", "build"])
    a = p.parse_args()
    {"prepare": prepare, "generate": generate, "build": build}[a.action]()
