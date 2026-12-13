"""Observational pilot after freeze. No training on these rows. No clipping."""

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from detector.data import PROC, RAW, SEED, domain, norm, read, sha, shingles, write
from detector.torch_model import TorchDetector, digest
from detector.web import topic
from scripts.estimate_cc_share import estimate
from scripts.fw_ranges import DUMPS

DEST = Path("results/gpu")


def ru_topic(s):
    stems = dict(
        news="новост|президент|выборы|полици|министр",
        technology="программ|сервер|гаджет|компьютер|технологи",
        science="наук|научн|исследован|университет",
        health="здоров|лечени|медицин|врач|больниц",
        sports="футбол|спорт|матч|тренер",
        food="рецепт|кухн|блюд|приготовлен",
        travel="путешеств|турист|отел|отпуск",
        education="школ|учител|обучен|студент",
        commerce="покуп|клиент|компани|стоимост|доставк|продаж",
        personal="меня|моя|мой|мне",
    )
    return next((k for k, v in stems.items() if re.search(r"\b(" + v + r")", s, re.I)), "other")


def raw_records():
    for dump in DUMPS:
        path = RAW / "fw_sample" / (dump + ".jsonl")
        meta = json.loads(path.with_suffix(".json").read_text())
        assert digest(path) == meta["sha256"]
        for r in read(path):
            yield "en", r
    ru = pq.ParquetFile(next((RAW / "fw2").rglob("*.parquet")))
    for batch in ru.iter_batches(512):
        for r in batch.to_pylist():
            yield "ru", r


def samples(limit=512):
    old = [
        r
        for name in ["pairs", "web", "fresh_web", "gpu_pairs", "ru_originals"]
        for r in read(PROC / (name + ".jsonl"))
    ]
    blocked = {domain(r["source_url"]) for r in old}
    words = set().union(*(shingles(r["text"]) for r in old))
    seen = set()
    counts = Counter()
    bins = defaultdict(list)
    rng = random.Random(SEED)
    for lang, r in raw_records():
        year = int(str(r["date"])[:4])
        if year < 2018 or r["language_score"] < 0.85:
            continue
        host = domain(r["url"])
        if host in blocked or not host:
            continue
        txt = norm(r["text"])
        h = sha(txt.casefold())
        if h in seen or len(txt) < 200 or "\ufffd" in txt:
            continue
        grams = shingles(txt[:700])
        if not grams or len(grams & words) > 0.25 * len(grams):
            continue
        seen.add(h)
        key = (year, lang)
        counts[key] += 1
        i = len(bins[key]) if len(bins[key]) < limit else rng.randrange(counts[key])
        if i >= limit:
            continue
        item = dict(
            id=h,
            year=year,
            lang=lang,
            domain=host,
            date=r["date"],
            warc_id=r["id"],
            dump=r["dump"],
            topic=topic(txt[:3000]) if lang == "en" else ru_topic(txt[:3000]),
            text=txt,
            length=len(txt),
        )
        if i == len(bins[key]):
            bins[key].append(item)
        else:
            bins[key][i] = item
    return [r for k in sorted(bins) for r in bins[k]], {str(k): v for k, v in counts.items()}


def main():
    det = TorchDetector()
    evals = json.loads((DEST / (det.name + ".json")).read_text())
    assert (
        digest("data/cache/fw_inputs.jsonl")
        == json.loads(Path("data/manifests/fw_sample.json").read_text())["sha256"]
    )
    rows = list(read("data/cache/fw_inputs.jsonl"))
    counts = json.loads(Path("data/manifests/fw_sample.json").read_text())["eligible"]
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        for r, v in zip(batch, det.predict([x["text"] for x in batch]), strict=True):
            r.update(score=float(v), pred=int(v >= det.threshold))
            del r["text"]
    write(DEST / "cc_predictions.jsonl", rows)
    summarize(evals, rows, counts, det.profile())


def summarize(evals, rows, counts, profile, *, dest=DEST, references=None, publish=True):
    references = references or {"ru": "fresh_ru", "en": "fresh_web"}
    rng = np.random.default_rng(SEED)
    log = dict(eligible=counts, profile=profile, groups={})
    with (dest / "cc_share.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow("year lang domain n_docs raw_share corrected_share ci_low ci_high".split())
        for year, lang in sorted({(x["year"], x["lang"]) for x in rows}):
            k = references[lang]
            m = evals[k]
            batch = [r for r in rows if r["year"] == year and r["lang"] == lang]
            top = [d for d, n in Counter(r["domain"] for r in batch).most_common(10)]
            topics = sorted({"topic/" + r["topic"] for r in batch})
            for key in ["ALL"] + top + topics:
                sub = [r for r in batch if key in ["ALL", r["domain"], "topic/" + r["topic"]]]
                values, meta = estimate(
                    sub, (m["fp"], m["n_neg"]), (m["tp"], m["n_pos"]), rng, boundary=True
                )
                out.writerow([year, lang, key, *values])
                log["groups"][f"{year}/{lang}/{key}"] = dict(reference=k, **meta)
                if key == "ALL":
                    print(year, lang, values, flush=True)
    if publish:
        Path("cc_share.csv").write_bytes((dest / "cc_share.csv").read_bytes())
    (dest / "cc_uncertainty.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    import sys

    if "--reuse" in sys.argv:
        previous = json.loads((DEST / "cc_uncertainty.json").read_text())
        profile = previous["profile"]
        evals = json.loads((DEST / (profile["model"] + ".json")).read_text())
        summarize(evals, list(read(DEST / "cc_predictions.jsonl")), previous["eligible"], profile)
    elif "--prepare" in sys.argv:
        rows, counts = samples()
        write("data/cache/fw_inputs.jsonl", rows)
        sources = [json.loads(p.read_text()) for p in sorted((RAW / "fw_sample").glob("*.json"))]
        Path("data/manifests/fw_sample.json").write_text(
            json.dumps(
                dict(
                    eligible=counts,
                    n=len(rows),
                    sha256=digest("data/cache/fw_inputs.jsonl"),
                    sources=sources,
                ),
                indent=2,
            )
        )
        print(len(rows), counts)
    else:
        main()
