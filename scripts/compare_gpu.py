"""Descriptive post-selection controls. Has no path for saving a new model."""

import csv
import gc
import json
import time

import numpy as np
import torch

from detector.metrics import evaluate
from detector.torch_model import OUT, Encoder, digest, infer
from scripts.freeze_gpu import all_trials
from scripts.test_gpu import DEST, views
from scripts.train_gpu import LOG, dataset


def compare():
    cfg = json.loads((OUT / "selected.json").read_text())
    assert digest("results/gpu/validation.csv") == cfg["validation_sha256"]
    _, checks = dataset(True)
    tests = {k: v for k, v in views().items() if not k.startswith("beemo")}
    history = {}
    for trial in all_trials():
        name = trial["name"]
        state = OUT / (name + ".safetensors")
        assert trial["sha256"] == digest(state)
        start = time.monotonic()
        model = Encoder(trial["recipe"], restoring=True)
        model.restore(state)
        model.cuda()
        rows = sum(checks.values(), []) + sum(tests.values(), [])
        scores = infer(model, model.tokenize([r["text"] for r in rows]))
        expected = np.load(LOG / (name + ".npy"))
        delta = float(np.max(abs(scores[: len(expected)] - expected)))
        print(name, "max validation delta", delta, flush=True)
        assert delta <= 1e-3
        i = len(expected)
        result = {}
        th = trial["metrics"]["thresholds"]
        for k, sub in tests.items():
            result[k] = evaluate(sub, scores[i : i + len(sub)], *th)
            if k == "previous_test":
                for ln in ["en", "ru"]:
                    mask = np.array([r["lang"] == ln for r in sub])
                    result[k + "/lang/" + ln] = evaluate(
                        [r for r in sub if r["lang"] == ln], scores[i : i + len(sub)][mask], *th
                    )
            i += len(sub)
        np.save(DEST / (name + ".test.npy"), scores[len(expected) :])
        history[name] = dict(
            metrics=result, max_validation_delta=delta, elapsed_s=time.monotonic() - start
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
        (DEST / "comparison.json").write_text(json.dumps(history, indent=2))
    with (DEST / "comparison.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(
            "model AP ROC_AUC TPR_at_FPR_1pct F1 RU_AP EN_AP fresh_RU_AP previous_web_AP unknown_Phi_AP fresh_web_AP web_FPR web_TPR paraphrase_recall dev_seconds vram_train_mib".split()
        )
        for trial in all_trials():
            name = trial["name"]
            m = history[name]["metrics"]
            w = m["fresh_web"]
            t = m["previous_test"]
            out.writerow(
                [
                    name,
                    t["ap"],
                    t["auc"],
                    t["tpr1"],
                    t["f1"],
                    m["previous_test/lang/ru"]["ap"],
                    m["previous_test/lang/en"]["ap"],
                    m["fresh_ru"]["ap"],
                    m["previous_web"]["ap"],
                    m["fresh_phi"]["ap"],
                    w["ap"],
                    w["fpr"],
                    w["recall"],
                    m["previous_paraphrase"]["recall"],
                    trial["score_s"],
                    trial["peak_mib"],
                ]
            )


if __name__ == "__main__":
    compare()
