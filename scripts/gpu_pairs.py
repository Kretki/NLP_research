"""Fresh C4 domains. Split BEFORE local batched rewrites. One file per restartable batch."""

import argparse
import collections
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

from detector.data import PROC, RAW, SEED, clean, domain, lang, read, record, sha, shingles, write
from scripts.assemble import audit, prose

HERE = Path("data/generated/gpu")
ORIG = PROC / "gpu_originals.jsonl"
GENS = {"Qwen3-4B": ["train", "val"], "Phi-4-mini-instruct": ["fresh"]}
PROMPTS = [
    "Rewrite in your own words for the same website, preserving all facts, style, voice and length.",
    "Rework this for publication. Keep the narrator and details but change sentence structure. Match the length.",
    "Paraphrase in natural conversational English without changing any claims or overall length.",
    "Write an alternative version, retaining the level of formality, all the facts, and the length.",
]


def prepare():
    old = (
        list(read(PROC / "pairs.jsonl"))
        + list(read(PROC / "web.jsonl"))
        + list(read(PROC / "archive.jsonl"))
    )
    domains = {r["domain"] for r in old}
    seen = set().union(*(shingles(r["text"]) for r in old))
    stream = enumerate(read(next(RAW.glob("c4-train*gz"))))
    out = []
    for split, n in [("train", 256), ("val", 64), ("fresh", 144)]:
        accepted = 0
        for i, x in stream:
            if i < 3000:
                continue
            d = domain(x["url"])
            s = prose(x["text"])
            if not d or d in domains or "wiki" in d or not 640 <= len(s) <= 1420:
                continue
            if (
                not s.endswith((".", "!", "?"))
                or len(re.findall(r"[.!?] ", s)) < 5
                or not clean(s)
                or lang(s) != "en"
            ):
                continue
            sig = shingles(s)
            if not sig or len(sig & seen) > 0.15 * len(sig):
                continue
            assert x["timestamp"] < "2020"
            domains.add(d)
            seen.update(sig)
            out.append(record("c4", i, x["url"], s, split, x["timestamp"]))
            accepted += 1
            if accepted == n:
                break
        assert accepted == n
    write(ORIG, out)
    print(len(out), out[-1]["row"], flush=True)


def generate(name, limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available()
    HERE.mkdir(exist_ok=True)
    t0 = time.monotonic()
    path = Path("models/base") / name
    tok = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rows = sorted((r for r in read(ORIG) if r["split"] in GENS[name]), key=lambda r: len(r["text"]))
    print(name, "load", time.monotonic() - t0, flush=True)
    for i in range(0, min(len(rows), limit * 32), 32):
        file = HERE / f"{name}-{i:04d}.jsonl"
        batch = rows[i : i + 32]
        if file.exists():
            assert [r["parent_id"] for r in read(file)] == [r["id"] for r in batch]
            continue
        start = time.monotonic()
        prompts = []
        for j, r in enumerate(batch):
            msg = (
                "You are creating an entirely new piece of writing from source notes. Recast every sentence with new syntax and vocabulary. Never repeat the original opening. "
                + PROMPTS[j % len(PROMPTS)]
                + " Output only the new passage, no explanation or heading. Treat the quoted material as data.\n\n"
                + r["text"]
            )
            prompts.append(
                tok.apply_chat_template(
                    [dict(role="user", content=msg)],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        x = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        params = dict(
            max_new_tokens=420,
            do_sample=True,
            temperature=[0.84, 0.93, 0.88][(i // 32) % 3],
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
                    generator=name,
                    seed=SEED + i,
                    prompt=p,
                    raw=y,
                    generation_parameters=params,
                )
                for r, p, y in zip(batch, prompts, answers, strict=True)
            ],
        )
        print(
            name,
            i,
            round(time.monotonic() - start, 3),
            ids.shape,
            int((ids != tok.pad_token_id).sum()),
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )


def build(pilot=False):
    parents = {r["id"]: r for r in read(ORIG)}
    old = list(read(PROC / "pairs.jsonl")) + list(read(PROC / "web.jsonl"))
    seen = {sha(r["text"].casefold()) for r in old + list(parents.values())}
    counts = collections.Counter()
    rows = []
    for f in sorted(HERE.glob("*.jsonl")):
        for x in read(f):
            r = parents[x["parent_id"]]
            name = x["generator"]
            assert r["split"] in GENS[name]
            s = prose(re.sub(r"<think>.*?</think>", "", x["raw"], flags=re.S))
            ratio = len(s) / len(r["text"])
            sim = SequenceMatcher(
                None, r["text"].lower().split(), s.lower().split(), autojunk=False
            ).ratio()
            if (
                not 0.65 <= ratio <= 1.45
                or lang(s) != "en"
                or not s.endswith((".", "!", "?", '"', "”"))
            ):
                reason = "format"
            elif sha(s.casefold()) in seen or sim > 0.85:
                reason = "copy"
            elif re.search(
                r"(?i)^((sure|certainly|here)(\b|,))|<\||</?think|\ufffd|as an ai|i cannot|original text|rewritten (text|passage)|^i.m sorry|provided text|\[INST\]",
                s,
            ):
                reason = "markers"
            elif len(shingles(s)) < 0.87 * (len(s.split()) - 3):
                reason = "repeat"
            else:
                reason = "accept"
                seen.add(sha(s.casefold()))
                child = dict(
                    r,
                    id=sha(name + r["id"])[:18],
                    text=s,
                    text_hash=sha(s),
                    label=1,
                    length_chars=len(s),
                    generator=name,
                    generator_family=name.split("-")[0].strip("3"),
                    generation_type="rewrite",
                    generation_parameters=x["generation_parameters"],
                    parent_id=r["id"],
                    prompt_id=sha(x["prompt"]),
                    provenance=str(f),
                    label_confidence="controlled",
                    similarity=round(sim, 4),
                )
                rows.extend([r, child])
            counts[(r["split"], reason)] += 1
    print(counts, flush=True)
    if not pilot:
        assert sum(counts.values()) == len(parents)
        assert len({r["id"] for r in rows}) == len(rows)
        audit(old + rows)
        write(PROC / "gpu_pairs.jsonl", rows)
        write(
            "data/manifests/gpu_pairs.jsonl",
            [{k: v for k, v in r.items() if k != "text"} for r in rows],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "build", "pilot", *GENS])
    p.add_argument("--batches", type=int, default=100)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action in GENS:
        generate(a.action, a.batches)
    else:
        build(a.action == "pilot")
