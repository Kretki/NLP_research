"""Frozen diagnostics. Never call from the training scripts."""

import json
import re

import numpy as np

from detector.data import PROC, read
from detector.metrics import evaluate
from detector.torch_model import TorchDetector
from scripts.test_gpu import DEST, score_batched, views


def trim(s):
    v = re.split(r"(?<=[.!?])\s+", s)
    return " ".join(v[1:-1]) if len(v) > 3 else s


def shift(s):
    h = s.find(" ", len(s) // 2)
    return (s[h:] + " " + s[:h]).strip() if h > 0 else s


def main():
    det = TorchDetector()
    data = views()
    result = {}
    tests = {
        "base": lambda s: s,
        "whitespace": lambda s: "\n\n".join(s.split()),
        "punctuation": lambda s: re.sub(r"[!?;:—–]", ".", s),
        "no_format": lambda s: re.sub(r"[*#_\u2022]|(?:^|\n)\s*(?:\d+[.)]|-)\s*", " ", s),
        "strip_edges": trim,
        "prefix_180": lambda s: s[:180],
        "relocate": shift,
        "mask_models": lambda s: re.sub(
            r"(?i)\b(?:ChatGPT|GPT[- ]?\d\w*|Claude|AI|artificial intelligence)\b", "the system", s
        ),
    }
    for split in ["fresh_web", "fresh_ru", "fresh_phi"]:
        rows = data[split]
        for k, fn in tests.items():
            transformed = [dict(r, text=fn(r["text"])) for r in rows]
            s = score_batched(det, transformed)
            if k == "base":
                ref = s
            m = evaluate(rows, s, det.threshold, det.cfg["low_threshold"])
            result[split + "/" + k] = dict(
                modified=sum(r["text"] != x["text"] for r, x in zip(rows, transformed)),
                flips=int(np.sum((s >= det.threshold) != (ref >= det.threshold))),
                mean_delta=float(np.mean(abs(s - ref))),
                **m,
            )
        if split != "fresh_web":
            # Deliberately ambiguous mixtures have no binary ground truth.
            pairs = [
                (r["text"], x["text"])
                for r, x in zip(rows[::2], rows[1::2], strict=True)
                if x["parent_id"] == r["id"]
            ]
            assert len(pairs) * 2 == len(rows)
            for position in range(3):
                docs = []
                for h, x in pairs:
                    pieces = [h] * 3
                    pieces[position] = x
                    docs.append(dict(text=" ".join(pieces)))
                s = score_batched(det, docs)
                result[split + "/mixed_" + str(position)] = dict(
                    n=len(pairs), flagged=int(sum(s >= det.threshold)), mean=float(np.mean(s))
                )
    ambiguous = list(read(PROC / "borderline.jsonl"))
    scores = score_batched(det, ambiguous)
    result["ambiguous_edits"] = dict(n=len(scores), flagged=int(sum(scores >= det.threshold)))
    (DEST / "robustness.json").write_text(json.dumps(result, indent=2))
    print("Completed", len(result), "diagnostics")


if __name__ == "__main__":
    main()
