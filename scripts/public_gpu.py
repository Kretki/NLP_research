"""Descriptive public evaluation only. Never change weights or thresholds."""

import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from detector.classic import Style, bounded
from detector.inference import adjust
from detector.neural import BASE, Q2, LastBlock, batch, load, tokenize
from detector.torch_model import OUT, Encoder, digest, infer
from scripts.freeze_gpu import all_trials
from scripts.public_methods import DEST, cut, emit, inputs


@torch.inference_mode()
def judge(df):
    t, m = load(Q2)
    m.cuda()
    labels = [t.encode(c, add_special_tokens=False) for c in ("0", "1")]
    assert all(len(x) == 1 for x in labels)
    ids = tokenize(t, df.text.tolist(), True)
    scores = []
    for i in range(0, len(ids), 32):
        x, _, n = batch(ids[i : i + 32])
        h = m.model(x.cuda(), use_cache=False).last_hidden_state
        z = h[torch.arange(len(x)), n - 1] @ m.lm_head.weight[[p[0] for p in labels]].T
        scores.extend((z[:, 1] - z[:, 0]).cpu().tolist())
    emit(df, "judge", scores, cut("judge"))


def run_encoders(df):
    from collections import defaultdict

    groups = defaultdict(list)
    for trial in all_trials():
        r = trial["recipe"]
        key = (r["base"], r["prefix"]) if r["mode"] == "frozen" else (trial["name"],)
        groups[key].append(trial)
    texts = df.text.tolist()
    for tag in ["bce", "rank"]:
        cfg = json.loads(Path(f"experiments/detector/{tag}.json").read_text())["cfg"]
        groups[(cfg["name"],)] = [cfg]
    for key in sorted(groups, key=lambda k: (len(k) == 1, k[0])):
        trials = groups[key]
        if all((DEST / (t["name"] + ".json")).exists() for t in trials):
            continue
        start = time.monotonic()
        model = Encoder(trials[0]["recipe"], restoring=True)
        docs = model.tokenize(texts)
        features = None
        for t in trials:
            name = t["name"]
            path = OUT / (name + ".safetensors")
            assert digest(path) == (
                t["sha256"] if "sha256" in t else t["files"][str(path.relative_to(Path.cwd()))]
            )
            model.restore(path)
            model.cuda().eval()
            if t["recipe"]["mode"] == "frozen":
                if features is None:
                    features = infer(model, docs, batch=32, features=True)
                with torch.inference_mode():
                    s = (
                        model.head(
                            torch.tensor(
                                features[:, int(t["recipe"]["pool"] == "cls")],
                                device="cuda",
                                dtype=torch.float32,
                            )
                        )
                        .flatten()
                        .cpu()
                        .numpy()
                    )
            else:
                s = infer(model, docs, batch=32)
            if "calibration" in t:
                emit(df, name, adjust(texts, s, t["calibration"]), 1.0)
            else:
                emit(df, name, s, t["metrics"]["thresholds"][0])
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print("encoder", key, round(time.monotonic() - start, 1), flush=True)


@torch.inference_mode()
def likelihood(df):
    from detector.neural import statistics

    t, m = load(BASE)
    last_block = LastBlock(m)
    # Loading a trained block must not mutate the reference model.
    import copy

    head = copy.deepcopy(last_block)
    head.load_state_dict(torch.load("models/last_block.pt", weights_only=True))
    head.eval()
    m.cuda()
    data = tokenize(t, df.text.tolist())
    features = {k: [] for k in ("last", "mean", "middle", "partial", "prob")}
    tic = time.monotonic()
    for i in range(0, len(data), 16):
        x, mask, n = [s.cuda() for s in batch(data[i : i + 16])]
        out = m.model(x, use_cache=False, output_hidden_states=True)
        h = out.last_hidden_state
        features["last"].append(h[torch.arange(len(n)), n - 1].cpu().numpy())
        for k, z in [("mean", h), ("middle", out.hidden_states[12])]:
            features[k].append(((z * mask[:, :, None]).sum(1) / n[:, None]).cpu().numpy())
        features["partial"].append(
            head([z[: int(j)] for z, j in zip(out.hidden_states[-2].half().cpu(), n.tolist())]).numpy()
        )
        features["prob"].append(statistics(m.lm_head, h, x, mask).cpu().numpy())
        if i % 512 == 0:
            print("causal", i, round(time.monotonic() - tic, 1), flush=True)
    for k, v in features.items():
        z = np.concatenate(v)
        emit(
            df,
            k,
            z if k == "partial" else joblib.load("models/" + k + ".joblib").decision_function(z),
            cut(k),
        )
    p = np.hstack(
        (np.concatenate(features["prob"]), Style("lexical").transform(bounded(df.text.tolist())))
    )
    emit(
        df,
        "prob_style",
        joblib.load("models/prob_style.joblib").decision_function(p),
        cut("prob_style"),
    )


def gpu(df):
    assert torch.cuda.is_available()
    if not (DEST / "judge.json").exists():
        judge(df)
    run_encoders(df)
    if not (DEST / "prob_style.json").exists():
        likelihood(df)


if __name__ == "__main__":
    gpu(inputs())
