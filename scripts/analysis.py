"""Paired bootstrap of the AP difference, with groups preserved and complete ties."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detector.data import read
from detector.metrics import ci
from scripts.corpus import CFG, D

DEST = Path("results/detector")
FIG = Path("reports/figures")


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def bootstrap(y, a, b, group, seed, rounds=3000):
    # For Web each site has one class. For controlled rewrites each site has one pair.
    groups, ids = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(seed)
    n = len(groups)
    draws = rng.multinomial(n, [1 / n] * n, size=rounds)[:, ids]
    valid = ((draws @ y) > 0) & ((draws @ (1 - y)) > 0)
    draws = draws[valid]

    def aps(s):
        order = np.argsort(-s)
        endpoints = np.r_[np.diff(s[order]) != 0, True]
        positive = (draws[:, order] * y[order]).cumsum(1)[:, endpoints]
        total = draws[:, order].cumsum(1)[:, endpoints]
        return (np.diff(positive, axis=1, prepend=0) * positive / np.maximum(total, 1)).sum(
            1
        ) / positive[:, -1]

    aa, bb = aps(a), aps(b)

    def interval(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    return dict(
        valid=len(aa),
        sites=n,
        reference=interval(aa),
        detector=interval(bb),
        change=interval(bb - aa),
        delta=average_precision_score(y, b) - average_precision_score(y, a),
    )


def analyze():
    FIG.mkdir(parents=True, exist_ok=True)
    before, after = [table(DEST / (k + ".csv")) for k in ("reference", "detector")]
    assert [(r["split"], r["id"]) for r in before] == [(r["split"], r["id"]) for r in after]
    partial = Path("experiments/detector/partial.csv")
    if partial.exists():
        records = table(partial)
        assert after[: len(records)] == records
        print("replayed partial export", len(records))
    color = ["#67758b", "#00766c"]
    fig, ax = plt.subplots(3, 3, figsize=(11, 9), layout="constrained")
    stats = {}
    for i, (name, desc) in enumerate(
        [("ru_phi", "Phi-4 · RU"), ("en_phi", "Phi-4 · EN"), ("web", "Публикации · EN")]
    ):
        x, z = [[r for r in rows if r["split"] == name] for rows in [before, after]]
        a, b = [np.array([float(r["score"]) for r in rows]) for rows in (x, z)]
        y = np.array([int(r["label"]) for r in z])
        groups = [r["group"] for r in z]
        stats[name] = bootstrap(y, a, b, groups, CFG["seed"])
        lens = np.array([int(r["length"]) for r in z])
        stats[name].update(
            length_ap=average_precision_score(y, lens),
            inverse_length_ap=average_precision_score(y, -lens),
            median_human=float(np.median(lens[y == 0])),
            median_llm=float(np.median(lens[y == 1])),
        )
        p, t, h = ax[i]
        for s, c, label in zip([a, b], color, ["reference", "detector"], strict=True):
            prec, rec, _ = precision_recall_curve(y, s)
            fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
            p.step(
                rec,
                prec,
                where="post",
                lw=1.8,
                color=c,
                label=f"{label}   AP {average_precision_score(y, s):.3f}",
            )
            t.step(fpr, tpr, where="post", color=c, lw=1.8, label=label)
        p.set(
            xlim=(0, 1.01),
            ylim=(0, 1.04),
            xlabel="Полнота",
            ylabel="Точность",
            title=desc + f"   ·   n={len(y)}",
        )
        p.legend(loc="lower left", fontsize=9)
        t.set(xlim=(-0.003, 0.1), ylim=(0, 1.04), xlabel="FPR", ylabel="TPR", title="ROC при малом FPR")
        t.axvline(0.01, color="#bc6346", ls="--")
        t.set_xticks([0.0, 0.01, 0.04, 0.07, 0.10])
        bins = np.linspace(b.min() - 0.2, b.max() + 0.2, 21)
        for k, c, lab in zip([0, 1], ["#687298", "#00877a"], ["Архив", "LLM"], strict=True):
            h.hist(b[y == k], bins=bins, color=c, alpha=0.72, label=lab)
        h.axvline(1.0, color="#bc6346", ls="--")
        h.set(title="Распределение оценок", xlabel="Score", ylabel="Документы")
        h.legend(fontsize=9)
        for item in ax[i]:
            item.spines[["top", "right"]].set_visible(False)
            item.grid(alpha=0.14)
    fig.savefig(FIG / "quality_holdout.png", dpi=150)
    plt.close(fig)
    (DEST / "paired_bootstrap.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    error_groups = [
        "ru_phi",
        "en_phi",
        "web",
        "ru_archive",
        "en_archive",
        "reg_previous_paraphrase",
        "reg_beemo_edited",
    ]
    errors = []
    for group in error_groups:
        subset = [r for r in after if r["split"] == group]
        for kind in ["FP", "FN", "boundary"]:
            filtered = [
                r
                for r in subset
                if kind == "boundary"
                or (r["pred"] != r["label"] and r["pred"] == ("1" if kind == "FP" else "0"))
            ]
            errors += [
                dict(r, kind=kind)
                for r in sorted(
                    filtered, key=lambda r: abs(float(r["score"]) - 1), reverse=kind != "boundary"
                )[:5]
            ]
    with (DEST / "errors.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(errors[0]))
        out.writeheader()
        out.writerows(errors)
    report = {}
    for lang in ["ru", "en"]:
        rows = [
            r
            for r in read(D / "final.jsonl")
            if r["lang"] == lang and r["split"] == "test" and r["label"]
        ]
        index = {r["id"]: int(r["pred"]) for r in after if r["split"] == lang + "_phi"}
        for label, lo, hi in [("low", 0, 0.35), ("middle", 0.35, 0.65), ("high", 0.65, 1.0)]:
            flags = [index[r["id"]] for r in rows if lo <= r["similarity"] < hi]
            report[lang + "_" + label] = dict(
                n=len(flags), tp=sum(flags), ci=ci(sum(flags), len(flags))
            )
    (DEST / "similarity.json").write_text(json.dumps(report, indent=2))
    print(report)
    print(Counter(r["lang"] for r in read(D / "train.jsonl") if r["split"] == "train"))


def curves():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for tag, c, desc in [
        ("bce", "#984921", "BCE"),
        ("rank", "#5366ab", "BCE + пары"),
        ("rank3", "#097868", "Пары, 3 окна"),
    ]:
        runs = json.loads(Path(f"experiments/detector/{tag}.json").read_text())["history"]
        axes[0].plot(
            [r["epoch"] for r in runs], [r["objective"] for r in runs], color=c, label=desc, marker="o"
        )
    axes[0].set(title="Выбор модели", ylabel="Взвешенная AP", xlabel="Эпоха", xticks=[1, 2, 3, 4])
    axes[0].legend(fontsize=8, loc="lower center")
    for k, c in enumerate(["#67758b", "#00766c"]):
        model = ["reference", "detector"][k]
        stats = json.loads((DEST / (model + ".json")).read_text())
        sets = ["ru_phi", "en_phi", "web", "reg_beemo_edited"]
        axes[1].bar(
            np.arange(4) + k * 0.38,
            [stats[n]["recall"] for n in sets],
            width=0.37,
            color=c,
            label=model,
        )
    axes[1].set(
        title="Полнота на рабочем пороге",
        xticks=np.arange(4) + 0.19,
        xticklabels=["RU", "EN", "Сайты", "Правка"],
        ylim=(0, 1.05),
    )
    axes[1].legend(fontsize=9)
    cc = table(DEST / "cc_share.csv")
    for lang, c in [("ru", "#5366ab"), ("en", "#097868")]:
        subset = [r for r in cc if r["lang"] == lang and r["domain"] == "ALL"]
        axes[2].plot(
            [int(r["year"]) for r in subset],
            [100 * float(r["raw_share"]) for r in subset],
            marker="o",
            color=c,
            label=lang.upper(),
        )
    axes[2].set(
        title="Срабатывания на CC", ylabel="Доля документов, %", xlabel="Год обхода", ylim=(0, None)
    )
    axes[2].legend(fontsize=9)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.14)
    fig.savefig(FIG / "training_holdout.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    analyze()
    curves()
