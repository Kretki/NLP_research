"""Train mmBERT on disjoint rewrites. Select on validation, then calibrate on independent hosts."""

import csv
import gc
import json
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from detector.data import read, sha
from detector.inference import MODEL_CONFIG, adjust
from detector.metrics import evaluate
from detector.torch_model import OUT, ROOT, Encoder, digest, infer
from scripts.calibration import calibrate, cutoff
from scripts.corpus import CFG, D
from scripts.train_gpu import dataset

LOG = Path("experiments/detector")
OLD = json.loads(
    ((OUT / "selected.json") if (OUT / "selected.json").exists() else MODEL_CONFIG).read_text()
)


def data():
    train, checks = dataset(True)
    rows = list(read(D / "train.jsonl"))
    assert not any(x["split"].startswith("test") for x in rows)
    train += [x for x in rows if x["split"] == "train"]
    for lang in ("en", "ru"):
        checks[lang + "_dev"] = [x for x in rows if x["split"] == "dev" and x["lang"] == lang]
    cal = [x for x in rows if x["split"] in ("cal", "cal_human")]
    used = set()
    for part in [train, sum(checks.values(), []), cal]:
        groups = {x["source_document_id"] for x in part}
        assert not used & groups
        used.update(groups)
    return train, checks, cal


def fit_epoch(model, tokens, y, pairs, opt, schedule, rng, rank):
    model.train()
    order = list(range(len(pairs)))
    rng.shuffle(order)
    total = torch.zeros((), device="cuda")
    for start in range(0, len(order), CFG["batch"] // 2):
        opt.zero_grad(set_to_none=True)
        chunk = order[start : start + CFG["batch"] // 2]
        for j in range(0, len(chunk), 8):
            idx = [k for i in chunk[j : j + 8] for k in pairs[i]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model([tokens[k] for k in idx])
                loss = F.binary_cross_entropy_with_logits(z, y[idx])
                if rank:
                    loss += CFG["rank_weight"] * F.softplus(z[::2] - z[1::2]).mean()
            total += loss.detach() * (len(idx) // 2)
            (loss * (len(idx) / (2 * len(chunk)))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    return total.item() / len(order)


def assess(checks, scores, th=0.0, low=0.0):
    start = 0
    stats = {}
    for key, rs in checks.items():
        stats[key] = evaluate(rs, scores[start : start + len(rs)], th, low)
        start += len(rs)
    assert start == len(scores)
    return stats, sum(stats[k]["ap"] * w for k, w in CFG["weights"].items())


def trial(tag, train, checks, cal):
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    torch.manual_seed(CFG["seed"])
    rng = random.Random(CFG["seed"])
    reference = tag == "reference"
    recipe = dict(OLD["recipe"], windows=3 if tag == "rank3" else 2)
    name = OLD["name"] if reference else ("detector" if tag == "rank3" else "paired-" + tag)
    path = OUT / (name + ".safetensors")
    model = Encoder(recipe, restoring=reference)
    if reference:
        model.restore(path)
    model.cuda()
    load = time.monotonic() - start
    dev = sum(checks.values(), [])
    tic = time.monotonic()
    tokens, dt, ct = [model.tokenize([r["text"] for r in part]) for part in (train, dev, cal)]
    tok = time.monotonic() - tic
    by_id = {r["id"]: i for i, r in enumerate(train) if not r["label"]}
    pairs = [(by_id[r["source_document_id"]], i) for i, r in enumerate(train) if r["label"]]
    y = torch.tensor([r["label"] for r in train], device="cuda", dtype=torch.float32)
    assert len(set(k for p in pairs for k in p)) == len(train)
    opt = torch.optim.AdamW(
        [
            dict(params=model.body.parameters(), lr=CFG["learning_rate"]),
            dict(params=model.head.parameters(), lr=CFG["head_lr"]),
        ],
        weight_decay=0.01,
        fused=True,
    )
    steps = CFG["epochs"] * ((2 * len(pairs) + CFG["batch"] - 1) // CFG["batch"])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / max(1, int(0.1 * steps))) * max(0.1, 1 - s / steps)
    )
    history = []
    best = -1
    for epoch in [0] if reference else range(1, CFG["epochs"] + 1):
        tic = time.monotonic()
        loss = (
            None
            if reference
            else fit_epoch(model, tokens, y, pairs, opt, schedule, rng, tag.startswith("rank"))
        )
        fit_s = time.monotonic() - tic
        tic = time.monotonic()
        scores = infer(model, dt)
        stats, obj = assess(checks, scores)
        aps = {k: round(v["ap"], 6) for k, v in stats.items()}
        history.append(
            dict(
                epoch=epoch,
                loss=loss,
                fit_s=fit_s,
                score_s=time.monotonic() - tic,
                ap=aps,
                objective=obj,
            )
        )
        print(tag, epoch, round(obj, 5), aps, round(fit_s, 2), flush=True)
        if obj > best:
            if not reference:
                save_file(model.learned(), path)
            best_epoch, best, dev_raw = epoch, obj, scores
    if not reference:
        model.restore(path)
    raw = infer(model, ct)
    specs, low, cal_metrics = calibrate(cal, raw)
    global_cut = cutoff([r["label"] for r in cal], raw, CFG["max_calibration_fpr"])
    validation, _ = assess(checks, adjust([r["text"] for r in dev], dev_raw, specs), 1.0, low)
    files = {k: v for k, v in OLD["files"].items() if not k.endswith("safetensors")}
    files[str(path.relative_to(ROOT))] = digest(path)
    cfg = dict(
        format=2,
        name=name,
        recipe=recipe,
        revision=OLD["revision"],
        files=files,
        threshold=1.0,
        low_threshold=low,
        calibration=specs,
        global_cut=global_cut,
        objective=best,
        epoch=best_epoch,
        trial=tag,
        selection=CFG["weights"],
        data_hash=sha(json.dumps([(r["id"], r["label"], sha(r["text"])) for r in train + dev + cal])),
        settings_hash=digest("configs/training.json"),
    )
    report = dict(
        cfg=cfg,
        n_train=len(train) if not reference else 1012,
        training_pairs_per_epoch=0 if reference else len(pairs),
        validation=validation,
        cal_metrics=cal_metrics,
        history=history,
        settings=CFG,
        load_s=load,
        tokenize_s=tok,
        seconds=time.monotonic() - start,
        vram_mib=torch.cuda.max_memory_allocated() / 2**20,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    if reference:
        report["legacy"] = assess(checks, dev_raw, OLD["threshold"], OLD["low_threshold"])[0]
    (LOG / (tag + ".json")).write_text(json.dumps(report, indent=2))
    np.savez(LOG / (tag + ".npz"), validation=dev_raw, calibration=raw)
    return report


def main():
    LOG.mkdir(exist_ok=True, parents=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    train, checks, cal = data()
    records = []
    for tag in ["reference", "bce", "rank", "rank3"]:
        r = trial(tag, train, checks, cal)
        records.append(r)
        gc.collect()
        torch.cuda.empty_cache()
    winner = max(records, key=lambda r: r["cfg"]["objective"])["cfg"]
    with (LOG / "validation.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "epoch", "objective", *checks, "seconds", "peak_mib"])
        for r in records:
            c = r["cfg"]
            writer.writerow(
                [
                    c["trial"],
                    c["epoch"],
                    c["objective"],
                    *[r["history"][c["epoch"] - 1]["ap"][k] for k in checks],
                    r["seconds"],
                    r["vram_mib"],
                ]
            )
    MODEL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CONFIG.write_text(json.dumps(winner, indent=2))
    print("frozen", winner["trial"], digest(MODEL_CONFIG), flush=True)


if __name__ == "__main__":
    main()
