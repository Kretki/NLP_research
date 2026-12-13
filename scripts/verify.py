"""Audit test and deployment artifacts without running a new optimization."""

import csv
import json
import zipfile
from pathlib import Path

import numpy as np

from detector.data import read, sha, shingles
from detector.inference import MODEL_CONFIG
from detector.metrics import metrics
from detector.torch_model import digest
from scripts.corpus import D, M
from scripts.package import ARCHIVE
from scripts.train import LOG, data

DEST = Path("results/detector")


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def verify():
    e = json.loads((DEST / "evaluation.json").read_text())
    cfg = json.loads(MODEL_CONFIG.read_text())
    assert digest(MODEL_CONFIG) == e["frozen"]
    for path, sig in cfg["files"].items():
        assert digest(path) == sig
    for f, sig in e["test"].items():
        assert digest(D / f) == sig
    assert digest("configs/training.json") == cfg["settings_hash"]
    train, checks, cal = data()
    tagged = train + sum(checks.values(), []) + cal
    assert cfg["data_hash"] == sha(json.dumps([(r["id"], r["label"], sha(r["text"])) for r in tagged]))
    assert not any(r.get("generator_family") == "Phi" for r in tagged)
    for section in ["final", "web", "train", "originals"]:
        for r, v in zip(read(D / (section + ".jsonl")), read(M / (section + ".jsonl")), strict=True):
            assert sha(r.pop("text")) == r["text_hash"] and r == v
    for r in json.loads((M / "ranges.json").read_text()):
        assert digest(r["file"]) == r["sha256"]
    val = table(LOG / "validation.csv")
    assert max(val, key=lambda r: float(r["objective"]))["trial"] == cfg["trial"]
    for r in val:
        name = r["trial"]
        report = json.loads((LOG / (name + ".json")).read_text())
        assert float(r["objective"]) == max(v["objective"] for v in report["history"])
    old = {x["domain"] for x in tagged}
    new = list(read(D / "web.jsonl")) + [
        r for r in read(D / "final.jsonl") if r["split"].startswith("test")
    ]
    assert not old & {x["domain"] for x in new}
    assert not {x["text_hash"] for x in tagged} & {r["text_hash"] for r in new}
    # Check that even approximate copies in the added corpus do not match external benchmark prompts.
    sig = set().union(*(shingles(x["text"]) for x in read(D / "final.jsonl")))
    for x in read("data/processed/beemo.jsonl"):
        grams = shingles(x["text"])
        assert not grams or len(grams & sig) < 0.5 * len(grams)
    predictions = 0
    for key in ["detector", "reference", "reference_recal", "detector_global"]:
        rows = table(DEST / (key + ".csv"))
        predictions += len(rows)
        stats = json.loads((DEST / (key + ".json")).read_text())
        assert {r["split"] for r in rows} == set(stats)
        for k, m in stats.items():
            batch = [r for r in rows if r["split"] == k]
            assert m["n"] == len(batch) == len({r["id"] for r in batch})
            scores = np.array([float(r["score"]) for r in batch])
            assert np.isfinite(scores).all()
            assert np.array_equal(scores >= m["threshold"], [int(r["pred"]) for r in batch])
            if "positive" in m:
                assert all(not r["label"] for r in batch)
                assert m["positive"] == int(sum(scores >= m["threshold"]))
            else:
                recomputed = metrics(
                    [int(r["label"]) for r in batch], scores, m["threshold"], m["low_threshold"]
                )
                del recomputed["brier"]
                assert recomputed == m
    print(predictions, "prediction rows verified", flush=True)
    b = json.loads((DEST / "benchmark.json").read_text())
    assert (
        b["docs"] == 3000
        and b["max_chars"] == 650000
        and b["max_delta"] <= 0.001
        and b["changed"] == 0
        and b["device"] == "cuda"
    )
    for i, r in enumerate(b["runs"]):
        assert r["sha256"] == digest(DEST / f"bench{i}.csv")
        assert (
            0 < r["elapsed_s"] <= 1800
            and r["peak_mib"] < 32768
            and 0 < r["profile"]["vram_mib"] < 16384
        )
    sources = json.loads((DEST / "cc_assumptions.json").read_text())
    cc = list(read(DEST / "cc_predictions.jsonl"))
    assert len(cc) == len({r["id"] for r in cc}) == 7680
    assert not {r["domain"] for r in read(D / "originals.jsonl")} & {r["domain"] for r in cc}
    for r in table(DEST / "cc_share.csv"):
        sub = [
            x
            for x in cc
            if str(x["year"]) == r["year"]
            and x["lang"] == r["lang"]
            and r["domain"] in ["ALL", x["domain"], "topic/" + x["topic"]]
        ]
        m = sources[r["lang"]]
        f, t = m["fp"] / m["n_neg"], m["tp"] / m["n_pos"]
        assert len(sub) == int(r["n_docs"])
        share = np.mean([x["pred"] for x in sub])
        assert np.isclose(share, float(r["raw_share"])) and np.isclose(
            (share - f) / (t - f), float(r["corrected_share"])
        )
        assert float(r["ci_low"]) <= float(r["ci_high"])
    p = json.loads((DEST / "portable.json").read_text())
    assert p["sha256"] == digest(ARCHIVE) and p["max_delta"] <= 0.001
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        for name in z.namelist():
            with z.open(name) as f:
                import hashlib

                assert hashlib.file_digest(f, "sha256").hexdigest() == digest(name)
    print("Freeze, splits, validation, metrics, CC, benchmark and archive verified.")


if __name__ == "__main__":
    verify()
