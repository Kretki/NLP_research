"""Observational C4 pilot or a dated FineWeb/FineWeb2 JSONL stream."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from detector.data import CFG, PROC, RAW, SEED, domain, lang, norm, read, sha, shingles, write
from detector.web import topic


def sample(path, limit):
    # Deterministic reservoir separately per crawl year and language.
    rng = random.Random(SEED)
    excluded = list(read(PROC / "web.jsonl")) + list(read(PROC / "pairs.jsonl"))
    blocked = {r["domain"] for r in excluded}
    blocked.update(["wordpress.com"])
    grams = set().union(*(shingles(r["text"]) for r in excluded))
    seen = set()
    counts = Counter()
    bins = defaultdict(list)
    for row, r in enumerate(read(path)):
        year = int((r.get("timestamp") or r["date"])[:4])
        d = domain(r["url"])
        if d in blocked or not d:
            continue
        txt = norm(r["text"])
        if len(txt) < 200 or "\ufffd" in txt:
            continue
        key = sha(txt.casefold())
        if key in seen:
            continue
        seen.add(key)
        ln = lang(txt[:2000])
        if ln not in ("en", "ru"):
            continue
        if "c4-validation" in str(path) and ln != "en":
            continue
        grams0 = shingles(txt[:600])
        if not grams0 or len(grams0 & grams) > 0.35 * len(grams0):
            continue
        b = (year, ln)
        counts[b] += 1
        i = len(bins[b]) if len(bins[b]) < limit else rng.randrange(counts[b])
        if i >= limit:
            continue
        host = urlsplit(r["url"]).hostname.lower().removeprefix("www.")
        item = dict(
            id=key,
            text=txt,
            year=year,
            lang=ln,
            domain=host,
            topic=topic(txt[:3000]),
            row=row,
            length=len(txt),
        )
        if i == len(bins[b]):
            bins[b].append(item)
        else:
            bins[b][i] = item
    return [r for key in sorted(bins) for r in bins[key]], {str(k): v for k, v in counts.items()}


def estimate(rows, fpr, tpr, rng, *, boundary=False):
    # Cluster bootstrap between sites. Within one site only document uncertainty is identifiable.
    groups = defaultdict(list)
    for r in rows:
        groups[r["domain"]].append(r["pred"])
    n = len(rows)
    raw = sum(r["pred"] for r in rows) / n
    f, t = fpr[0] / fpr[1], tpr[0] / tpr[1]
    central = (raw - f) / (t - f) if t != f else None
    K = 3000
    if len(groups) > 1:
        a = np.array([[sum(z), len(z)] for z in groups.values()])
        # Poisson cluster weights keep the workspace bounded.
        draws = []
        for i in range(0, K, 50):
            w = rng.poisson(1, (50, len(a)))
            num, den = (w @ a).T
            draws.extend(np.divide(num, den, out=np.full(50, raw), where=den != 0))
        q = np.array(draws)
    else:
        q = rng.binomial(n, raw, K) / n

    def posterior(pair):
        return rng.beta(pair[0] + 0.5, pair[1] - pair[0] + 0.5, K)

    # All-zero / all-one samples give a degenerate ordinary bootstrap.
    # Bound the effective number of independent observations by the Kish
    # size for the site weights (document count within a single site).
    if boundary and raw in (0, 1):
        eff = n * n / sum(len(group) ** 2 for group in groups.values()) if len(groups) > 1 else n
        q = posterior((eff * raw, eff))
    fdraw, tdraw = posterior(fpr), posterior(tpr)
    corrected = (q - fdraw) / (tdraw - fdraw)
    return [n, raw, central, *np.quantile(corrected, [0.025, 0.975])], dict(
        sites=len(groups),
        inversions=float(np.mean(tdraw <= fdraw)),
        near_singular=float(np.mean(abs(tdraw - fdraw) < 0.05)),
        raw_interval=np.quantile(q, [0.025, 0.975]).tolist(),
        sensitivity=[
            (raw - ff) / (tt - ff) if abs(tt - ff) > 1e-10 else None
            for ff, tt in [
                (f, t),
                (max(f - 0.05, 0), min(1, t + 0.1)),
                (min(f + 0.05, 1), max(t - 0.1, 0)),
            ]
        ],
    )


def main():
    from detector.runtime import Detector

    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, default=next(RAW.glob("c4-validation*gz"), None))
    p.add_argument("--limit", type=int, default=CFG["cc_limit"])
    p.add_argument("--output", default="results/cc_share_cpu.csv")
    args = p.parse_args()
    det = Detector()
    metrics = json.loads(Path("results/test.json").read_text())[det.name]["web_test"]
    fpr = (metrics["fp"], metrics["n_neg"])
    tpr = (metrics["tp"], metrics["n_pos"])
    rows, counts = sample(args.path, args.limit)
    print("eligible", counts, len(rows), flush=True)
    if not rows:
        raise ValueError("Empty sample")
    for i in range(0, len(rows), 32):
        sub = rows[i : i + 32]
        for r, v in zip(sub, det.predict([r["text"] for r in sub]), strict=True):
            r.update(score=float(v), pred=int(v >= det.threshold))
    write("results/cc_predictions.jsonl", ({k: v for k, v in r.items() if k != "text"} for r in rows))
    rng = np.random.default_rng(SEED)
    meta = dict(eligible=counts, web_fp=fpr, web_tp=tpr, seed=SEED, by_group={})
    with open(args.output, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow("year lang domain n_docs raw_share corrected_share ci_low ci_high".split())
        for y, ln in sorted(set((r["year"], r["lang"]) for r in rows)):
            part = [r for r in rows if r["year"] == y and r["lang"] == ln]
            domains = [d for d, _ in Counter(r["domain"] for r in part).most_common(15)]
            topics = sorted({r["topic"] for r in part})
            for name in ["ALL"] + domains + ["topic/" + t for t in topics]:
                sub = [r for r in part if name in ("ALL", r["domain"], "topic/" + r["topic"])]
                values, details = estimate(sub, fpr, tpr, rng)
                out.writerow([y, ln, name, *values])
                meta["by_group"][f"{y}/{ln}/{name}"] = details
    meta["length_check"] = {}
    for lo, hi in [(0, 540), (540, 3501), (3501, 10000), (10000, 1_000_000_000)]:
        sub = [r for r in rows if lo <= r["length"] < hi]
        if sub:
            meta["length_check"][str(lo)] = [len(sub), sum(r["pred"] for r in sub) / len(sub)]
    Path("results/cc_uncertainty.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
