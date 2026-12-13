"""Re-score the same frozen CC pilot. The original estimates remain intact."""

import json
from pathlib import Path

from detector.data import read, write
from detector.inference import MODEL_CONFIG, WebDetector
from detector.torch_model import digest
from scripts.cc_gpu import summarize
from scripts.test_gpu import score_batched

DEST = Path("results/detector")


def run():
    assert digest(MODEL_CONFIG) == json.loads((DEST / "evaluation.json").read_text())["frozen"]
    meta = json.loads(Path("data/manifests/fw_sample.json").read_text())
    path = Path("data/cache/fw_inputs.jsonl")
    assert digest(path) == meta["sha256"]
    rows = list(read(path))
    model = WebDetector()
    scores = score_batched(model, rows)
    for r, v in zip(rows, scores, strict=True):
        del r["text"]
        r.update(score=float(v), pred=int(v >= model.threshold))
    write(DEST / "cc_predictions.jsonl", rows)
    stats = json.loads((DEST / "detector.json").read_text())
    # Historical negatives and held-out Phi positives are a scenario, not a population survey.
    refs = {
        lang: dict(
            fp=stats[lang + "_archive"]["fp"],
            n_neg=stats[lang + "_archive"]["n_neg"],
            tp=stats[lang + "_phi"]["tp"],
            n_pos=stats[lang + "_phi"]["n_pos"],
        )
        for lang in ["ru", "en"]
    }
    (DEST / "cc_assumptions.json").write_text(json.dumps(refs, indent=2))
    summarize(
        refs,
        rows,
        meta["eligible"],
        model.profile(),
        dest=DEST,
        references={"en": "en", "ru": "ru"},
        publish=False,
    )


if __name__ == "__main__":
    run()
