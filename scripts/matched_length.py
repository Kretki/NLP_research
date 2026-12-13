"""Post-freeze sensitivity only. Same exact character count for every document."""

import json
from pathlib import Path

from detector.data import read
from detector.inference import MODEL_CONFIG, WebDetector
from detector.metrics import evaluate
from detector.torch_model import TorchDetector, digest
from scripts.corpus import D
from scripts.test_gpu import score_batched

DEST = Path("results/detector")


def run():
    assert digest(MODEL_CONFIG) == json.loads((DEST / "evaluation.json").read_text())["frozen"]
    rows = [x for x in read(D / "web.jsonl") if x["label_confidence"] != "Silver"]
    size = 480
    assert min(len(x["text"]) for x in rows) >= size
    output = {}
    for k, cls in [("reference", TorchDetector), ("detector", WebDetector)]:
        model = cls()
        output[k] = {}
        for i, name in enumerate(["first", "middle", "last"]):
            batch = []
            for x in rows:
                start = (len(x["text"]) - size) * i // 2
                batch.append(dict(x, text=x["text"][start : start + size]))
            scores = score_batched(model, batch)
            values = evaluate(batch, scores, model.threshold, model.cfg["low_threshold"])
            del values["brier"]
            output[k][name] = dict(
                metrics=values, scores=dict(zip([r["id"] for r in rows], scores, strict=True))
            )
            print(k, name, values["ap"], values["tp"], values["fp"], flush=True)
        del model
    (DEST / "matched.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    run()
