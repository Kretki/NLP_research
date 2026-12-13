"""Optional frozen BERT-family comparison. No published results without real checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from detector.classic import bounded
from detector.data import sha
from detector.experiment import get, labels, ordinary
from detector.metrics import evaluate, thresholds


def run():
    import torch
    from transformers import AutoModel, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument(
        "checkpoint",
        choices=["intfloat/multilingual-e5-base", "jhu-clsp/mmBERT-base", "jhu-clsp/mmBERT-small"],
    )
    p.add_argument("--revision", required=True)
    p.add_argument("--pool", choices=["mean", "cls"], default="mean")
    p.add_argument("--no-prefix", action="store_true")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.checkpoint, revision=a.revision, local_files_only=True)
    m = AutoModel.from_pretrained(a.checkpoint, revision=a.revision, local_files_only=True).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(device)
    prefix = "query: " if "e5" in a.checkpoint and not a.no_prefix else ""

    def emb(rows):
        texts = bounded([r["text"] for r in rows])
        dest = Path("data/cache") / ("emb-" + sha(json.dumps(vars(a)) + json.dumps(texts)) + ".npy")
        if not dest.exists():
            result = []
            with torch.no_grad():
                for j in range(0, len(rows), 8):
                    x = tok(
                        [prefix + s for s in texts[j : j + 8]],
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(device)
                    y = m(**x).last_hidden_state
                    mask = x.attention_mask[:, :, None]
                    e = y[:, 0] if a.pool == "cls" else (y * mask).sum(1) / mask.sum(1)
                    result.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
            np.save(dest, np.vstack(result))
        return np.load(dest)

    train, val, dev = get("train"), ordinary(get("val")), get("web_dev")
    model = LogisticRegression(C=10).fit(emb(train), labels(train))
    v = model.decision_function(emb(val))
    th = thresholds(labels(val), v)
    obj = dict(
        config=vars(a),
        val=evaluate(val, v, *th),
        web_dev=evaluate(dev, model.decision_function(emb(dev)), *th),
    )
    Path("experiments/optional-" + sha(str(a))[:10] + ".json").write_text(json.dumps(obj, indent=2))


if __name__ == "__main__":
    run()
