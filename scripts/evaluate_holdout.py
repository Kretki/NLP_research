"""Independent test and descriptive regression on previously seen benchmarks, only after freeze."""

import csv
import html
import json
import re
from pathlib import Path

import numpy as np

from detector.data import norm, read
from detector.inference import MODEL_CONFIG, WebDetector, adjust
from detector.metrics import evaluate
from detector.torch_model import TorchDetector, digest
from detector.web import extract
from scripts.assemble import prose
from scripts.clean_pairs import quality
from scripts.corpus import B, D
from scripts.test_gpu import score_batched, views

DEST = Path("results/detector")


def slices():
    rows = list(read(D / "final.jsonl"))
    assert [r for r in rows if not r["split"].startswith("test")] == list(read(D / "train.jsonl"))
    parts = {}
    for lang in ["ru", "en"]:
        pairs = [r for r in rows if r["lang"] == lang and r["split"] == "test"]
        assert pairs and all(r["generator"] == "Phi-4-mini-instruct" for r in pairs if r["label"])
        by_id = {r["id"]: r["text"] for r in pairs if not r["label"]}
        for r in pairs:
            assert (
                norm(extract("<article><p>" + html.escape(r["text"]) + "</p></article>")) == r["text"]
            )
        parts[lang + "_phi"] = pairs
        parts[lang + "_archive"] = [r for r in rows if r["lang"] == lang and r["split"] == "test_human"]
        # Stress only. No binary ground truth assigned to hybrid texts.
        mixed = []
        for r in pairs:
            if r["label"]:
                s = by_id[r["source_document_id"]]
                b = r["text"]
                mixed.append(
                    dict(r, id=r["id"] + "-mix", text=s[: len(s) // 2] + " " + b[len(b) // 2 :])
                )
        parts[lang + "_mixed"] = mixed
    # Record almost-verbatim editing as a separate unlabelled stress test.
    originals = {r["id"]: r for r in read(D / "originals.jsonl") if r["split"] == "test"}
    for path in sorted(B.glob("test-*.jsonl")):
        for response in read(path):
            h = originals[response["parent_id"]]
            if quality(response, h)[0] != "copy":
                continue
            s = prose(re.sub(r"<think>.*?</think>", "", response["raw"], flags=re.S | re.I))
            if s.casefold() == h["text"].casefold():
                continue
            parts.setdefault(h["lang"] + "_light", []).append(
                dict(h, id=h["id"] + "-light", text=s, generator=response["generator"])
            )
    web = list(read(D / "web.jsonl"))
    parts["web"] = [r for r in web if r["label_confidence"] != "Silver"]
    parts["silver"] = [r for r in web if r["label_confidence"] == "Silver"]
    parts["web_1000"] = [dict(r, id=r["id"] + "-clip", text=r["text"][:1000]) for r in parts["web"]]
    parts["web_mask"] = [
        dict(
            r,
            id=r["id"] + "-mask",
            text=re.sub(
                r"(?i)\b(?:ChatGPT|Claude(?: Code)?|OpenAI|Anthropic|GPT[- ]?\d*|AI|LLMs?|artificial intelligence)\b",
                "[term]",
                r["text"],
            ),
        )
        for r in parts["web"]
    ]
    for k, rs in views().items():
        parts["reg_" + k] = rs
    return parts


def report(key, parts, scores, th, low):
    summary = {}
    with (DEST / (key + ".csv")).open("w") as f:
        out = csv.writer(f)
        out.writerow(
            ["split", "id", "lang", "domain", "generator", "group", "length", "label", "score", "pred"]
        )
        for name, rows in parts.items():
            vals = np.array([scores[r["id"]] for r in rows])
            uncertain = name == "silver" or name.endswith(("_mixed", "_light"))
            if uncertain:
                summary[name] = dict(n=len(rows), positive=int((vals >= th).sum()), threshold=th)
            else:
                summary[name] = evaluate(rows, vals, th, low)
                del summary[name]["brier"]  # uncalibrated margins
            for r, s in zip(rows, vals, strict=True):
                out.writerow(
                    [
                        name,
                        r["id"],
                        r["lang"],
                        r["domain"],
                        r["generator"],
                        r.get("source_document_id", r["id"]),
                        len(r["text"]),
                        "" if uncertain else r["label"],
                        s,
                        int(s >= th),
                    ]
                )
            m = summary[name]
            if name in ("web", "ru_phi", "en_phi", "ru_archive", "en_archive"):
                print(key, name, m["n"], round(m.get("ap", 0), 4), m["tp"], m["fp"], flush=True)
    (DEST / (key + ".json")).write_text(json.dumps(summary, indent=2))
    return summary


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    frozen = digest(MODEL_CONFIG)
    cfg = json.loads(MODEL_CONFIG.read_text())
    parts = slices()
    unique = {}
    for rs in parts.values():
        for r in rs:
            assert unique.setdefault(r["id"], r)["text"] == r["text"]
    rows = list(unique.values())
    texts = [r["text"] for r in rows]
    info = dict(
        frozen=frozen, n=len(rows), test={f: digest(D / f) for f in ("final.jsonl", "web.jsonl")}
    )
    outputs = {}
    for key in ["detector", "reference"]:
        model = WebDetector() if key == "detector" else TorchDetector()
        values = score_batched(model, rows)
        outputs[key] = report(
            key,
            parts,
            dict(zip(unique, values, strict=True)),
            model.threshold,
            model.cfg["low_threshold"],
        )
        if key == "reference":
            ref = json.loads(Path("experiments/detector/reference.json").read_text())["cfg"]
            calibrated = adjust(texts, values, ref["calibration"])
            outputs["reference_recal"] = report(
                "reference_recal",
                parts,
                dict(zip(unique, calibrated, strict=True)),
                1.0,
                ref["low_threshold"],
            )
        else:
            from detector.inference import script_group

            specs = cfg["calibration"]
            original = [
                (v - 1) * specs[script_group(t)]["scale"] + specs[script_group(t)]["cut"]
                for t, v in zip(texts, values, strict=True)
            ]
            outputs["detector_global"] = report(
                "detector_global",
                parts,
                dict(zip(unique, original, strict=True)),
                cfg["global_cut"],
                cfg["global_cut"],
            )
        info[key] = model.profile()
        del model
    assert digest(MODEL_CONFIG) == frozen
    (DEST / "evaluation.json").write_text(json.dumps(info, indent=2))
    fields = (
        "n n_neg n_pos ap auc tpr1 f1 precision recall fpr fp tp fixed_fpr fixed_tpr positive".split()
    )
    with (DEST / "comparison.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["model", "slice", *fields])
        for key, d in outputs.items():
            for name, m in d.items():
                out.writerow([key, name, *[m.get(k) for k in fields]])


if __name__ == "__main__":
    run()
