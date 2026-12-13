"""One evaluation pass over the frozen splits. No model selection or fitting."""

import csv
import hashlib
import json
import time
from pathlib import Path

import joblib

from detector.data import IBM, PROC
from detector.experiment import NAMES, filter_rows, get, ordinary, score
from detector.metrics import evaluate


def restore(name):
    if name == "judge":
        return None
    if name == "partial":
        import torch

        from detector.neural import BASE, LastBlock, load

        net = LastBlock(load(BASE)[1])
        net.load_state_dict(torch.load("models/last_block.pt", weights_only=True))
        return net.eval()
    return joblib.load("models/" + name + ".joblib")


def main():
    cfg = json.loads(Path("models/selected.json").read_text())
    for key in ("web", "pairs"):
        assert (
            hashlib.sha256((PROC / (key + ".jsonl")).read_bytes()).hexdigest() == cfg[key + "_sha256"]
        )
    primary = ordinary(get("test"))
    para = filter_rows(get("test"), generation_type="paraphrase")
    arrays = {
        "test": primary,
        "paraphrase": para,
        "web_test": get("web_test"),
        "controlled": get("controlled"),
        "silver": get("silver"),
    }
    allrows = sum(arrays.values(), [])
    index = {r["id"]: i for i, r in enumerate(allrows)}
    assert len(index) == len(allrows)
    human = filter_rows(primary, label=0)
    unknown = filter_rows(primary, generator=IBM)
    slices = dict(arrays)
    slices.update(
        unknown=human + unknown,
        known=[r for r in primary if r["generator"] != IBM],
        ru=filter_rows(primary, lang="ru"),
        en=filter_rows(primary, lang="en"),
        unknown_matched=[
            r for r in human if r["source_document_id"] in {z["source_document_id"] for z in unknown}
        ]
        + unknown,
    )
    for k in ("generator", "generation_type"):
        for v in sorted({r[k] for r in primary if r["label"]}):
            slices[k + "_" + v] = human + filter_rows(primary, **{k: v})
    for k, a, b in [
        ("tiny", 0, 250),
        ("short", 250, 1000),
        ("medium", 1000, 10000),
        ("long", 10000, 100000),
        ("extreme", 100000, 1000000),
    ]:
        for ds in ("test", "web_test"):
            slices[ds + "_" + k] = [r for r in arrays[ds] if a <= len(r["text"]) < b]
    res = {}
    pred = []
    for name in NAMES:
        log = json.loads(Path("experiments/" + name + ".json").read_text())
        assert log["data_sha"] == cfg["train_val_dev"], name
        th = log["thresholds"]
        t = time.perf_counter()
        m = restore(name)
        loaded = time.perf_counter()
        scores = score(name, m, allrows)
        stats = dict(load_s=loaded - t, head_s=time.perf_counter() - loaded)
        for k, sub in slices.items():
            if sub:
                stats[k] = evaluate(sub, scores[[index[r["id"]] for r in sub]], *th)
        res[name] = stats
        print(name, *[round(stats[k]["ap"], 3) for k in ("test", "unknown", "web_test")], flush=True)
        for k, sub in arrays.items():
            for r in sub:
                v = scores[index[r["id"]]]
                pred.append(
                    dict(
                        model=name,
                        split=k,
                        id=r["id"],
                        label=r["label"],
                        score=float(v),
                        pred=int(v >= th[0]),
                    )
                )
    Path("results/test.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    with open("results/test_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pred[0]))
        w.writeheader()
        w.writerows(pred)


if __name__ == "__main__":
    main()
