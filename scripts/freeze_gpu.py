"""Model selection uses validation predictions only. Test hashes have no scores."""

import csv
import json

from detector.data import PROC
from detector.runtime import Detector
from detector.torch_model import OUT, ROOT, digest
from scripts.train_gpu import LOG, dataset, measure


def all_trials():
    return [
        json.loads(p.read_text())
        for p in sorted(LOG.glob("*.json"))
        if p.name.startswith(("mmBERT-", "multilingual-"))
    ]


def classic():
    _, checks = dataset(True)
    d = Detector()
    y = d.predict([r["text"] for r in sum(checks.values(), [])])
    stats = measure(checks, y)
    print("hybrid, historical CPU AP objective", stats["objective"])
    (LOG / "classic_validation.json").write_text(json.dumps(stats, indent=2))


def freeze():
    trials = all_trials()
    assert len(trials) >= 14
    ranking = sorted(trials, key=lambda t: -t["metrics"]["objective"])
    winner = ranking[0]
    for r in ranking:
        m = r["metrics"]
        print(
            r["name"],
            round(m["objective"], 4),
            round(m["web_dev"]["ap"], 4),
            m["web_dev"]["fp"],
            m["web_dev"]["tp"],
            round(m["ru"]["ap"], 3),
        )
    table = []
    for r in ranking:
        m = r["metrics"]
        row = dict(
            model=r["name"],
            objective=m["objective"],
            fit_s=r["fit_s"],
            embedding_s=r.get("embedding_s", 0),
            score_s=r["score_s"],
            peak_mib=r["peak_mib"],
            rss_mib=r["rss_mib"],
            learned_bytes=r["weights_bytes"],
        )
        for key in ["val", "long_val", "web_dev", "ru", "en"]:
            for f in ["ap", "f1", "tpr1", "auc", "fpr", "recall", "fixed_fpr", "fixed_tpr"]:
                row[key + "_" + f] = m[key][f]
        row["pareto"] = not any(
            t["metrics"]["objective"] > m["objective"] and t["score_s"] <= r["score_s"] for t in ranking
        )
        table.append(row)
    with open("results/gpu/validation.csv", "w") as f:
        out = csv.DictWriter(f, fieldnames=table[0])
        out.writeheader()
        out.writerows(table)
    classic()
    base = ROOT / "models/base" / winner["recipe"]["base"]
    weights = OUT / (winner["name"] + ".safetensors")
    assert digest(weights) == winner["sha256"]
    paths = [
        base / x
        for x in [
            "config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "model.safetensors" if "e5" in base.name else "pytorch_model.bin",
        ]
    ]
    if winner["recipe"]["mode"] == "full":
        paths = paths[:-1]
    files = {str(p.relative_to(ROOT)): digest(p) for p in [weights] + paths}
    h = [
        PROC / (key + ".jsonl")
        for key in ("pairs", "web", "gpu_pairs", "fresh_web", "ru_pairs", "beemo")
    ]
    best, low = winner["metrics"]["thresholds"]
    final = dict(
        name=winner["name"],
        recipe=winner["recipe"],
        revision=winner["revision"],
        files=files,
        datasets={str(p): digest(p) for p in h},
        threshold=best,
        low_threshold=low,
        objective=winner["metrics"]["objective"],
        selection="max weighted AP on val / long_val / web_dev",
        validation_sha256=digest("results/gpu/validation.csv"),
    )
    target = OUT / "selected.json"
    if target.exists() and json.loads(target.read_text()) != final:
        raise RuntimeError("Already frozen")
    target.write_text(json.dumps(final, indent=2))
    print("frozen", winner["name"], best, low)


if __name__ == "__main__":
    freeze()
