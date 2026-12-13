"""One reproducible CUDA trial per invocation. Never score any test row here."""

import argparse
import json
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F

from detector.data import PROC, read, sha
from detector.experiment import get, labels, ordinary, text
from detector.metrics import evaluate, thresholds
from detector.torch_model import OUT, Encoder, digest, infer, sync

CFG = json.loads(Path("configs/gpu.json").read_text())
LOG = Path("experiments/gpu")
SEED = CFG["seed"]


def dataset(extended):
    add = [r for r in read(PROC / "gpu_pairs.jsonl") if r["split"] in ("train", "val")]
    train = get("train") + ([r for r in add if r["split"] == "train"] if extended else [])
    checks = {
        "val": ordinary(get("val")),
        "long_val": [r for r in add if r["split"] == "val"],
        "web_dev": get("web_dev"),
    }
    assert not {r["source_document_id"] for r in train} & {
        r["source_document_id"] for rs in checks.values() for r in rs
    }
    return train, checks


def measure(checks, scores):
    rows = sum(checks.values(), [])
    offsets = np.cumsum([0] + [len(v) for v in checks.values()])
    # Choose the F1 and low-FPR operating points on paired validation + archival dev negatives.
    # No published Gold positive is used to set a threshold.
    keep = np.array([r["split"] == "val" or not r["label"] for r in rows])
    th = thresholds(labels(rows)[keep], scores[keep])
    stats = {
        key: evaluate(rs, scores[lo:hi], *th)
        for (key, rs), lo, hi in zip(checks.items(), offsets, offsets[1:])
    }
    for lang in ["ru", "en"]:
        use = np.array([r["lang"] == lang and r["split"] == "val" for r in rows])
        stats[lang] = evaluate([r for r, k in zip(rows, use) if k], scores[use], *th)
    stats["objective"] = sum(stats[key]["ap"] * weight for key, weight in CFG["selection"].items())
    stats["thresholds"] = th
    return stats


def save_result(name, info, model, stats, history, scores):
    weights = OUT / (name + ".safetensors")
    save_file(model.learned(), weights)
    info = dict(
        info,
        name=name,
        recipe=dict(model.recipe),
        metrics=stats,
        history=history,
        params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        weights_bytes=weights.stat().st_size,
        sha256=digest(weights),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    np.save(LOG / (name + ".npy"), scores)
    (LOG / (name + ".json")).write_text(json.dumps(info, indent=2))
    print(
        name,
        {k: round(stats[k]["ap"], 4) for k in ("val", "long_val", "web_dev", "ru")},
        "objective",
        round(stats["objective"], 4),
        flush=True,
    )


def frozen(model, name, train, checks, tokens, info):
    path = Path("data/cache") / (
        "gpu-"
        + sha(
            json.dumps(model.recipe)
            + info["data_sha"]
            + info["revision"]
            + digest("detector/torch_model.py")
        )
        + ".npy"
    )
    start = time.monotonic()
    info["cached"] = path.exists()
    if not path.exists():
        features = infer(model, tokens, features=True)
        np.save(path, features)
    else:
        features = np.load(path)
    info["embedding_s"] = time.monotonic() - start
    for i, pool in enumerate(["mean", "cls"]):
        model.recipe["pool"] = pool
        start = time.monotonic()
        lr = LogisticRegression(C=30, class_weight="balanced", max_iter=1000, random_state=SEED)
        lr.fit(features[: len(train), i], labels(train))
        with torch.no_grad():
            model.head.weight.copy_(torch.from_numpy(lr.coef_))
            model.head.bias.copy_(torch.from_numpy(lr.intercept_))
        sync("cuda")
        info["fit_s"] = time.monotonic() - start
        start = time.monotonic()
        scores = infer(model, tokens[len(train) :])
        info["score_s"] = time.monotonic() - start
        stats = measure(checks, scores)
        save_result(name + "-" + pool, info, model, stats, [], scores)


def tune(model, name, train, checks, tokens, info):
    mode = model.recipe["mode"]
    lr = CFG["lora_lr" if mode == "lora" else "lr"]
    batch = CFG["batch"]
    accum = CFG["accumulation"]
    epochs = CFG["epochs"]
    steps = epochs * ((len(train) + batch * accum - 1) // (batch * accum))
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in model.body.parameters() if p.requires_grad], lr=lr),
            dict(params=model.head.parameters(), lr=CFG["head_lr"]),
        ],
        weight_decay=0.01,
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / max(1, int(0.1 * steps))) * max(0.1, 1 - s / steps)
    )
    y = labels(train)
    weights = torch.tensor(len(y) / (2 * np.bincount(y)), device="cuda", dtype=torch.float32)
    y = torch.tensor(y, device="cuda")
    rng = random.Random(SEED)
    ids = list(range(len(train)))
    history = []
    best = -1
    fitted = scored = 0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        rng.shuffle(ids)
        loss_sum = torch.zeros((), device="cuda")
        for i in range(0, len(ids), batch * accum):
            opt.zero_grad(set_to_none=True)
            group = ids[i : i + batch * accum]
            for j in range(0, len(group), batch):
                chunk = group[j : j + batch]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model([tokens[k] for k in chunk])
                    loss = F.binary_cross_entropy_with_logits(
                        z, y[chunk].float(), weight=weights[y[chunk]], reduction="sum"
                    )
                loss_sum += loss.detach()
                (loss / len(group)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        sync("cuda")
        fitted += time.monotonic() - start
        start = time.monotonic()
        scores = infer(model, tokens[len(train) :])
        scored += time.monotonic() - start
        stats = measure(checks, scores)
        history.append(
            dict(
                epoch=epoch,
                loss=loss_sum.item() / len(ids),
                metrics=stats,
                fit_s=fitted,
                score_s=scored,
            )
        )
        print(
            name,
            epoch,
            round(history[-1]["loss"], 4),
            round(stats["objective"], 4),
            round(fitted, 2),
            flush=True,
        )
        if stats["objective"] > best:
            best = stats["objective"]
            best_epoch = epoch
            best_scores = scores
            best_stats = stats
            best_state = model.learned()
        if epoch - best_epoch >= CFG["patience"]:
            break
    model.load_state_dict(best_state, strict=False)
    info.update(fit_s=fitted, score_s=scored / len(history), best_epoch=best_epoch)
    save_result(name, info, model, best_stats, history, best_scores)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=CFG["encoders"])
    p.add_argument("mode", choices=["frozen", "partial", "full", "lora"])
    p.add_argument("--original", action="store_true")
    p.add_argument("--no-prefix", action="store_true")
    p.add_argument("--windows", type=int, default=CFG["windows"], choices=[1, 2, 3])
    a = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required for this series")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    train, checks = dataset(not a.original)
    rows = train + sum(checks.values(), [])
    recipe = dict(
        base=a.base,
        mode=a.mode,
        pool="mean",
        tokens=CFG["tokens"],
        windows=a.windows,
        prefix="query: " if "e5" in a.base and not a.no_prefix else "",
    )
    name = (
        a.base
        + "-"
        + a.mode
        + ("-orig" if a.original else "")
        + ("-raw" if a.no_prefix else "")
        + (f"-w{a.windows}" if a.windows != 3 else "")
    )
    if (OUT / "selected.json").exists() and json.loads((OUT / "selected.json").read_text())["name"] in [
        name,
        name + "-mean",
        name + "-cls",
    ]:
        raise RuntimeError("Frozen weights protected. Retrain in a clean copy.")
    start = time.monotonic()
    model = Encoder(recipe).cuda()
    sync("cuda")
    load_s = time.monotonic() - start
    start = time.monotonic()
    tokens = model.tokenize(text(rows))
    token_s = time.monotonic() - start
    info = dict(
        hardware=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        revision=CFG["encoders"][a.base],
        config=CFG,
        load_s=load_s,
        token_s=token_s,
        n_train=len(train),
        data_sha=sha(json.dumps([(r["id"], r["text_hash"], r["label"]) for r in rows])),
        token_count=sum(len(w) for doc in tokens for w in doc),
        train_tokens=sum(len(w) for doc in tokens[: len(train)] for w in doc),
        training="original" if a.original else "extended",
        seed=SEED,
        train_precision="BF16 autocast" if a.mode != "frozen" else "FP32 encoder / CPU LR",
        eval_precision="FP32",
    )
    (frozen if a.mode == "frozen" else tune)(model, name, train, checks, tokens, info)


if __name__ == "__main__":
    main()
