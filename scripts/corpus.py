"""Fresh grouped samples. No document from an earlier study or CC sample is re-used."""

import collections
import json
import random
import re
from pathlib import Path

from detector.data import PROC, RAW, clean, domain, lang, read, record, shingles, write
from scripts.assemble import prose

CFG = json.loads(Path("configs/training.json").read_text())
D = PROC / "detector"
M = Path("data/manifests/detector")
B = Path("data/generated/detector")
MODELS = {"ru": "Qwen3-4B", "en": "SmolLM3-3B", "test": "Phi-4-mini-instruct"}


def previous():
    for name in [
        "pairs",
        "gpu_pairs",
        "ru_originals",
        "ru_pairs",
        "originals",
        "gpu_originals",
        "web",
        "archive",
        "fresh_web",
    ]:
        yield from read(PROC / (name + ".jsonl"))


def candidates(ln):
    if ln == "en":
        for i, r in enumerate(read(next(RAW.glob("c4-train*gz")))):
            if i >= 10000:
                yield i, r
    else:
        for path in sorted((RAW / "detector").glob("ru-*.jsonl")):
            offset = 1000 * int(path.stem.split("-")[1])
            for i, r in enumerate(read(path)):
                if r["language_score"] >= 0.96:
                    yield i + offset, r


def prepare():
    for folder in (B, D, M):
        folder.mkdir(parents=True, exist_ok=True)
    old = list(previous())
    hosts = {domain(r["source_url"]) for r in old}
    hosts.update(r["domain"] for r in read("results/gpu/cc_predictions.jsonl"))
    hosts.update(domain("https://" + r["domain"]) for r in read("results/cc_predictions.jsonl"))
    grams = set().union(*(shingles(r["text"]) for r in old))
    rng = random.Random(CFG["seed"])
    out = []
    for ln, config in CFG["counts"].items():
        pool = []
        for i, r in candidates(ln):
            stamp = r.get("timestamp") or r["date"]
            if not "2017" <= stamp < "2020" or not 450 < len(r["text"]) < 1900:
                continue
            host = domain(r["url"])
            if not host or host in hosts or "wiki" in host:
                continue
            s = prose(r["text"])
            if not 480 < len(s) < (1150 if ln == "ru" else 1610) or not s.endswith((".", "?", "!")):
                continue
            if len(re.findall(r"[.!?] ", s)) < 4 or not clean(s) or lang(s) != ln:
                continue
            if re.search(
                r"(?i)купить|доставк|корзин|заявк|зарегистр|комментари|подробн|читать далее|каталог|интернет-магазин|оплата|скачать|отзывы|прода[ём]|^[^а-яa-z]*\d|contact us|for sale|call now|book now|rating:|free trial|[<>]",
                s,
            ):
                continue
            sig = shingles(s)
            if not sig or len(sig & grams) > 0.12 * len(sig):
                continue
            grams.update(sig)
            hosts.add(host)
            item = record(
                "fineweb-2/rus_Cyrl/train" if ln == "ru" else "c4", i, r["url"], s, "pending", stamp
            )
            if ln == "ru":
                item.update(warc_id=r["id"], dump=r["dump"])
            pool.append(item)
            if ln == "en" and len(pool) >= sum(config.values()) + 100:
                break
        print(ln, len(pool), flush=True)
        assert len(pool) >= sum(config.values())
        rng.shuffle(pool)
        for split, n in config.items():
            for _ in range(n):
                item = pool.pop()
                item["split"] = split
                item["assigned"] = (
                    None if split.endswith("human") else MODELS["test" if split == "test" else ln]
                )
                out.append(item)
    assert len({r["domain"] for r in out}) == len(out)
    write(D / "originals.jsonl", out)
    write(M / "originals.jsonl", [{k: v for k, v in x.items() if k != "text"} for x in out])
    print(collections.Counter((r["lang"], r["split"]) for r in out))


if __name__ == "__main__":
    prepare()
