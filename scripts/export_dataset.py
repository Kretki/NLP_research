"""Export one copy per document and validate the submission against the frozen run."""

import collections
import csv
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from detector.data import domain, read, sha, write
from detector.inference import MODEL_CONFIG
from detector.torch_model import digest
from scripts.corpus import D, M
from scripts.train import data

DATA = Path("data/processed/dataset.jsonl")
COLUMNS = "year lang domain n_docs raw_share corrected_share ci_low ci_high".split()


def assemble():
    train, checks, cal = data()
    docs = {}
    groups = {}
    hashes = {}

    def add(rows, split, subset):
        for x in rows:
            key = x["id"]
            assert sha(x["text"]) == x["text_hash"] and x["label"] in (0, 1)
            assert groups.setdefault(x["source_document_id"], split) == split
            assert hashes.setdefault(x["text_hash"], split) == split
            if key in docs:
                assert docs[key]["text"] == x["text"] and docs[key]["split"] == split
                docs[key]["subsets"].append(subset)
                docs[key].update({k: v for k, v in x.items() if k not in docs[key]})
            else:
                docs[key] = dict(x, source_split=x["split"], split=split, subsets=[subset])

    add(train, "train", "train")
    for k, rs in checks.items():
        add(rs, "validation", k)
    add(cal, "calibration", "calibration")
    for r in read(D / "final.jsonl"):
        if r["split"].startswith("test"):
            add([r], "test", r["lang"] + ("_phi" if r["split"] == "test" else "_archive"))
    add([x for x in read(D / "web.jsonl") if x["label_confidence"] != "Silver"], "test", "web")
    rows = list(docs.values())
    cfg = json.loads(MODEL_CONFIG.read_text())
    calibration_data = [(x["id"], x["label"], x["text_hash"]) for x in rows if x["split"] != "test"]
    assert sha(json.dumps(calibration_data)) == cfg["data_hash"]
    write(DATA, rows)
    write(
        M / "dataset.jsonl",
        [
            {k: v for k, v in r.items() if k not in ("text", "source_url", "archive", "provenance")}
            for r in rows
        ],
    )
    assert len(rows) == len(list(read(DATA))) == 3317
    return rows


def cc():
    path = Path("results/detector/cc_share.csv")
    samples = list(read("results/detector/cc_predictions.jsonl"))
    ref = json.loads(Path("results/detector/cc_assumptions.json").read_text())
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COLUMNS
        records = list(reader)
    keys = set()
    for r in records:
        year, lang, tag = r["year"], r["lang"], r["domain"]
        assert (year, lang, tag) not in keys
        keys.add((year, lang, tag))
        subset = [
            x
            for x in samples
            if str(x["year"]) == year
            and x["lang"] == lang
            and tag in ("ALL", x["domain"], "topic/" + x["topic"])
        ]
        assert len(subset) == int(r["n_docs"]) > 0
        q = sum(x["pred"] for x in subset) / len(subset)
        m = ref[lang]
        fp, tp = m["fp"] / m["n_neg"], m["tp"] / m["n_pos"]
        assert math.isclose(q, float(r["raw_share"])) and math.isclose(
            (q - fp) / (tp - fp), float(r["corrected_share"])
        )
        lo, hi = float(r["ci_low"]), float(r["ci_high"])
        assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
    assert sum(int(x["n_docs"]) for x in records if x["domain"] == "ALL") == len(samples) == 7680
    Path("cc_share.csv").write_bytes(path.read_bytes())
    return dict(columns=COLUMNS, rows=len(records), documents=len(samples), sha256=digest(path))


def main():
    rows = assemble()
    public = pq.read_table("public.parquet", columns=["text", "url"]).to_pylist()
    source = [r for r in rows if r["split"] != "test"]
    audit = {}
    for k in ["text", "url", "domain"]:

        def field(r):
            u = r.get("source_url") or r.get("url") or ""
            return (
                sha(" ".join(r["text"].casefold().split()))
                if k == "text"
                else (domain(u) if k == "domain" else u)
            )

        known = {field(r) for r in source}
        audit[k] = sum(field(r) in known for r in public)
    cfg = json.loads(MODEL_CONFIG.read_text())
    for name, h in cfg["files"].items():
        assert digest(name) == h
    counts = {
        s: dict(collections.Counter("llm" if r["label"] else "human" for r in rows if r["split"] == s))
        for s in ["train", "validation", "calibration", "test"]
    }
    info = dict(
        dataset=str(DATA),
        rows=len(rows),
        classes=counts,
        sha256=digest(DATA),
        overlap_public=audit,
        weights=cfg["files"],
        freeze=digest(MODEL_CONFIG),
        cc=cc(),
    )
    print(json.dumps(info, indent=2))
    (M / "delivery.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
