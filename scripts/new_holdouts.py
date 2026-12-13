"""Materialize new test groups before freezing. No prediction or training here."""

import collections
import re
from pathlib import Path

import pyarrow.parquet as pq

from detector.data import PROC, RAW, lang, norm, read, record, sha, shingles, write
from detector.web import extract, topic
from scripts.assemble import audit

# HTML paragraph indices, zero based, end exclusive. Exclude captions, signatures and comments.
GOLD = {
    0: (21, 29, 17, "ChatGPT", "written entirely by ChatGPT"),
    3: (4, 25, 25, "ChatGPT", "written entirely by ChatGPT"),
    4: (1, 23, 23, "ChatGPT", "written entirely by ChatGPT 4o"),
    6: (4, 31, 0, "Claude", "written by Claude"),
    8: (2, 21, 1, "Claude", "written by Claude"),
    10: (0, 34, 35, "Claude", "written by Claude"),
    11: (2, 17, 1, "Claude", "written and published by Claude Code"),
}
# Before any scores. Exclude listings, broken fragments, uncertain translations, template-like pages.
SKIP = {
    0,
    1,
    2,
    4,
    8,
    9,
    15,
    16,
    17,
    18,
    23,
    26,
    36,
    39,
    40,
    42,
    45,
    47,
    49,
    50,
    53,
    54,
    55,
    58,
    60,
    63,
    64,
    69,
    70,
    72,
    77,
    79,
    81,
    82,
    91,
    92,
    94,
    99,
    102,
    104,
    106,
    109,
    117,
    120,
    126,
    130,
    131,
    135,
    136,
    137,
    140,
    142,
}


def web():
    pages = Path("configs/web_new.txt").read_text().splitlines()
    result = []
    for j, r in enumerate(q for q in read(PROC / "gpu_originals.jsonl") if q["split"] == "fresh"):
        if j in SKIP:
            continue
        result.append(
            dict(
                r,
                archive="https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00000-of-01024.json.gz#row="
                + str(r["row"]),
                topic=topic(r["text"]),
            )
        )
    for i, (lo, hi, evidence, model, proof) in GOLD.items():
        url = pages[i]
        html = (RAW / (sha(url) + ".html")).read_text()
        lines = extract(html).splitlines()
        assert proof in lines[evidence] and not lo <= evidence < hi
        s = norm(" ".join(lines[lo:hi]))
        assert lang(s) == "en" and not re.search(
            r"(?i)written (entirely )?by (chatgpt|claude)|https?://", s
        )
        r = record("published", i, url, s, "fresh")
        if i in (0, 4):
            r["domain"] = {0: "quadrant.org.au", 4: "xylon.me.uk"}[i]
        r.update(
            label=1,
            generator=model,
            generator_family=model,
            generation_type="published",
            label_confidence="Gold",
            provenance="article-specific disclosure",
            evidence=proof,
            evidence_line=evidence,
            body_range=[lo, hi],
            html_sha256=sha(html),
            topic=topic(s),
        )
        result.append(r)
    old = list(read(PROC / "web.jsonl")) + list(read(PROC / "pairs.jsonl"))
    assert not {r["domain"] for r in result} & {
        r["domain"] for r in old + list(read(PROC / "gpu_originals.jsonl")) if r["split"] != "fresh"
    }
    assert len(set(r["domain"] for r in result)) == len(result)
    audit(old + result)
    write(PROC / "fresh_web.jsonl", result)
    write(
        "data/manifests/fresh_web.jsonl", [{k: v for k, v in r.items() if k != "text"} for r in result]
    )
    print("web", collections.Counter(r["label"] for r in result))


def beemo():
    old = [
        r for name in ["pairs", "web", "gpu_pairs", "fresh_web"] for r in read(PROC / (name + ".jsonl"))
    ]
    seen = {sha(norm(r["text"]).casefold()) for r in old}
    grams = set().union(*(shingles(r["text"]) for r in old))
    accepted = set()
    rows = []
    for x in pq.read_table(next((RAW / "beemo/data").glob("*.parquet"))).to_pylist():
        if x["prompt_id"] in accepted:
            continue
        samples = [norm(x[k] or "") for k in ("human_output", "model_output", "human_edits")]
        hashes = [sha(s.casefold()) for s in samples]
        if len(set(hashes)) != 3 or seen.intersection(hashes):
            continue
        if any(len(s) < 80 or "\ufffd" in s or lang(s) != "en" for s in samples):
            continue
        sig = [shingles(s) for s in samples]
        if any(not g or len(g & grams) > 0.35 * len(g) for g in sig):
            continue
        accepted.add(x["prompt_id"])
        seen.update(hashes)
        for k, s in enumerate(samples):
            rows.append(
                dict(
                    id=f"beemo-{x['id']}-{k}",
                    source_document_id=x["prompt_id"],
                    source="beemo",
                    lang="en",
                    label=int(k != 0),
                    split="external",
                    domain=x["category"],
                    text=s,
                    text_hash=sha(s),
                    generator=x["model"] if k else "human",
                    pair_model=x["model"],
                    generation_type=["human", "raw", "expert"][k],
                )
            )
    print("beemo", len(rows), len(accepted))
    write(PROC / "beemo.jsonl", rows)
    write("data/manifests/beemo.jsonl", [{k: v for k, v in r.items() if k != "text"} for r in rows])


if __name__ == "__main__":
    web()
    if (PROC / "gpu_pairs.jsonl").exists():
        beemo()
