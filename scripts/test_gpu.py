"""Post-freeze evaluation, including the previous CPU model on the identical controls."""

import csv
import html
import json
from pathlib import Path

import numpy as np

from detector.data import PROC, norm, read
from detector.experiment import get, ordinary
from detector.metrics import evaluate
from detector.runtime import Detector
from detector.torch_model import OUT, TorchDetector, digest
from detector.web import extract

DEST = Path("results/gpu")


def views():
    test = get("test")
    old = ordinary(test)
    new = list(read(PROC / "fresh_web.jsonl"))
    beemo = list(read(PROC / "beemo.jsonl"))
    fields = {
        "previous_test": old,
        "previous_web": get("web_test"),
        "previous_paraphrase": [r for r in test if r["generation_type"] == "paraphrase"],
        "previous_controlled": get("controlled"),
        "fresh_web": new,
        "fresh_phi": [r for r in read(PROC / "gpu_pairs.jsonl") if r["split"] == "fresh"],
        "fresh_ru": list(read(PROC / "ru_pairs.jsonl")),
        "beemo_raw": [r for r in beemo if r["generation_type"] != "expert"],
        "beemo_edited": [r for r in beemo if r["generation_type"] != "raw"],
    }
    # A sensitivity check for the observed length mismatch in Gold articles.
    fields["fresh_web_1000"] = [dict(r, id=r["id"] + "-1k", text=r["text"][:1000]) for r in new]
    for key in ["fresh_phi", "fresh_ru"]:
        for r in fields[key]:
            s = norm(extract("<article><p>" + html.escape(r["text"]) + "</p></article>"))
            assert s == r["text"]
    return fields


def score_batched(model, rows):
    return np.concatenate(
        [model.predict([x["text"] for x in rows[i : i + 32]]) for i in range(0, len(rows), 32)]
    )


def run():
    cfg = json.loads((OUT / "selected.json").read_text())
    for p, h in cfg["datasets"].items():
        assert digest(p) == h
    tests = views()
    by_id = {}
    for rows in tests.values():
        for r in rows:
            assert by_id.setdefault(r["id"], r)["text"] == r["text"]
    unique = list(by_id.values())
    checkpoint = json.loads(Path("models/selected.json").read_text())
    for model, low in [
        (TorchDetector(), cfg["low_threshold"]),
        (Detector(), checkpoint["low_threshold"]),
    ]:
        scores = dict(zip(by_id, score_batched(model, unique), strict=True))
        result = {}
        out = []
        for split, rows in tests.items():
            vals = np.array([scores[r["id"]] for r in rows])
            result[split] = evaluate(rows, vals, model.threshold, low)
            print(
                model.name,
                split,
                len(rows),
                result[split].get("ap"),
                result[split]["fp"],
                result[split]["tp"],
                flush=True,
            )
            for x, v in zip(rows, vals, strict=True):
                out.append(
                    dict(
                        id=x["id"],
                        split=split,
                        lang=x["lang"],
                        label=x["label"],
                        score=v,
                        pred=int(v >= model.threshold),
                        generator=x["generator"],
                        length=len(x["text"]),
                        domain=x["domain"],
                        group=x.get("source_document_id", x["id"]),
                    )
                )
            for field in (
                ["pair_model", "domain"] if split.startswith("beemo") else ["lang", "generator"]
            ):
                for value in sorted({r[field] for r in rows}):
                    if value == "human":
                        continue
                    subset = [
                        r
                        for r in rows
                        if r[field] == value or (field == "generator" and not r["label"])
                    ]
                    result[f"{split}/{field}/{value}"] = evaluate(
                        subset, [scores[r["id"]] for r in subset], model.threshold, low
                    )
            for lo, hi in [(0, 200), (200, 1000), (1000, 3500), (3500, 10000000)]:
                subset = [r for r in rows if lo <= len(r["text"]) < hi]
                if subset:
                    result[f"{split}/chars/{lo}"] = evaluate(
                        subset, [scores[r["id"]] for r in subset], model.threshold, low
                    )
        with (DEST / f"{model.name}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=out[0])
            w.writeheader()
            w.writerows(out)
        (DEST / f"{model.name}.json").write_text(json.dumps(result, indent=2))
        if hasattr(model, "profile"):
            (DEST / "test_profile.json").write_text(json.dumps(model.profile(), indent=2))


if __name__ == "__main__":
    run()
