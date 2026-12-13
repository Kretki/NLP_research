"""Recompute the aggregate figures, AP intervals and the error index from saved scores."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detector.data import SEED
from detector.metrics import metrics

DEST = Path("results/gpu")
FIG = Path("reports/figures/gpu")
FIG.mkdir(parents=True, exist_ok=True)
CFG = json.loads(Path("models/gpu/selected.json").read_text())
NAME = CFG["name"]
SETS = ["fresh_phi", "fresh_ru", "fresh_web", "beemo_raw", "beemo_edited"]
TITLES = ["Phi-4 · EN", "Qwen3 · RU", "Веб · Gold", "Beemo", "После правки"]
COLORS = ["#006D77", "#3659A2", "#BB4322", "#8967A6", "#AE7320"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.alpha": 0.2,
        "axes.axisbelow": True,
    }
)


def raw(file):
    with open(file) as f:
        return list(csv.DictReader(f))


def save(fig, file):
    fig.tight_layout(pad=1.6)
    fig.savefig(FIG / (file + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def interval(rows, y, s, seed):
    # Re-sample complete prompt pairs. For unmatched Gold samples preserve class counts.
    rng = np.random.default_rng(seed)
    ids, groups = np.unique([r["group"] for r in rows], return_inverse=True)
    order = np.argsort(-s)
    ends = np.r_[np.where(np.diff(s[order]) != 0)[0], len(y) - 1]
    chunks = []
    for i in range(20):
        if len(ids) == len(rows):
            w = np.empty((50, len(rows)), int)
            for k in (0, 1):
                n = int((y == k).sum())
                w[:, y == k] = rng.multinomial(n, np.full(n, 1 / n), size=50)
        else:
            w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=50)[:, groups]
        count = w[:, order].cumsum(axis=1)[:, ends]
        correct = (w[:, order] * y[order]).cumsum(axis=1)[:, ends]
        recall = correct / correct[:, [-1]]
        prec = correct / np.maximum(count, 1)
        chunks.extend((np.diff(recall, axis=1, prepend=0) * prec).sum(1))
    return np.quantile(chunks, [0.025, 0.975]).tolist()


def main():
    m = json.loads((DEST / (NAME + ".json")).read_text())
    rows = raw(DEST / (NAME + ".csv"))
    errors = []
    ci = {}
    charts, ax = plt.subplots(1, 3, figsize=(14, 4.7))
    dist, dax = plt.subplots(2, 3, figsize=(13, 6.6))
    for j, k in enumerate(SETS):
        sub = [r for r in rows if r["split"] == k]
        y = np.array([int(r["label"]) for r in sub])
        s = np.array([float(r["score"]) for r in sub])
        th = CFG["threshold"]
        assert metrics(y, s, th, CFG["low_threshold"]) == m[k]
        ci[k] = interval(sub, y, s, SEED + j)
        for label, pred in [(0, 1), (1, 0)]:
            candidates = [r for r in sub if int(r["label"]) == label and int(r["pred"]) == pred]
            errors.extend(
                dict(r, kind="FP" if pred else "FN")
                for r in sorted(candidates, key=lambda r: -abs(float(r["score"]) - th))[:5]
            )
        errors.extend(
            dict(r, kind="border") for r in sorted(sub, key=lambda r: abs(float(r["score"]) - th))[:3]
        )
        p, r, _ = precision_recall_curve(y, s)
        f, t, _ = roc_curve(y, s)
        for a, x, z in zip(ax, [r, f, f], [p, t, t]):
            a.step(x, z, color=COLORS[j], label=TITLES[j], lw=1.6, where="post")
        a = dax.flat[j]
        edges = np.linspace(-9, 9, 38)
        for label, col in [(0, "#006D77"), (1, "#C75123")]:
            a.hist(
                s[y == label],
                bins=edges,
                weights=np.ones(sum(y == label)) / sum(y == label),
                alpha=0.7,
                color=col,
                label=["Люди", "LLM"][label],
            )
        a.axvline(th, color="#232E38", ls="--")
        a.set_title(TITLES[j])
        a.set_xlabel("Логит")
        a.set_ylabel("Доля внутри класса")
    ax[0].set(title="Precision–Recall", xlabel="Полнота", ylabel="Точность")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot([0, 1], [0, 1], color="#999999", ls=":")
    ax[1].set(title="ROC", xlabel="FPR", ylabel="TPR")
    ax[2].set(title="Ложные тревоги до 5%", xlabel="FPR", ylabel="TPR", xlim=(0, 0.05), ylim=(0, 1))
    ax[2].axvline(0.01, color="#222222", ls=":")
    save(charts, "curves")
    dax.flat[0].legend(frameon=False, fontsize=8)
    a = dax.flat[5]
    a.grid(False)
    a.axis("off")
    a.set_title("По выбранному порогу")
    a.table(
        cellText=[
            [TITLES[j]] + [m[k][f] for f in ("tn", "fp", "fn", "tp")] for j, k in enumerate(SETS)
        ],
        colLabels=["Набор", "TN", "FP", "FN", "TP"],
        colWidths=[0.40, 0.15, 0.15, 0.15, 0.15],
        cellLoc="center",
        bbox=[0, 0.1, 1, 0.8],
    )
    save(dist, "scores")
    (DEST / "ap_intervals.json").write_text(json.dumps(ci, indent=2))
    with (DEST / "errors.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=errors[0])
        writer.writeheader()
        writer.writerows(errors)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    val = raw(DEST / "validation.csv")
    for i, x in enumerate(val):
        a, b = float(x["score_s"]), float(x["objective"])
        ax[0].scatter(a, b, color="#B14326" if x["pareto"] == "True" else "#006D77")
        if i < 4:
            ax[0].annotate(str(i + 1), (a, b), xytext=(4, 4), textcoords="offset points")
    ax[0].set(xlabel="Секунды на 294 документа", ylabel="Взвешенная AP", title="Валидация и стоимость")
    for i, x in enumerate(val[:3]):
        h = json.loads(Path("experiments/gpu/" + x["model"] + ".json").read_text())["history"]
        ax[1].plot(
            [v["epoch"] for v in h],
            [v["metrics"]["objective"] for v in h],
            color=COLORS[i],
            marker="o",
            label=x["model"],
        )
    ax[1].set(title="Валидация по эпохам", xlabel="Эпоха", ylabel="Взвешенная AP", xticks=[1, 2, 3, 4])
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "training")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cc = raw(DEST / "cc_share.csv")
    meta = json.loads((DEST / "cc_uncertainty.json").read_text())["groups"]
    for i, lang in enumerate(["en", "ru"]):
        items = [x for x in cc if x["domain"] == "ALL" and x["lang"] == lang]
        xs = [int(x["year"]) for x in items]
        bounds = np.array([meta[f"{y}/{lang}/ALL"]["raw_interval"] for y in xs]) * 100
        ax[i].plot(xs, [100 * float(r["raw_share"]) for r in items], marker="o", color=COLORS[i])
        ax[i].fill_between(xs, bounds[:, 0], bounds[:, 1], color=COLORS[i], alpha=0.16)
        ax[i].set(
            title=lang.upper() + " · доля срабатываний",
            ylabel="Документы, %",
            xlabel="Год обхода",
            xticks=xs,
        )
    save(fig, "cc")
    split_fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    def bars(a, items, title, xlabel):
        keys = list(items)
        v = np.arange(len(keys))
        a.barh(v, [items[k][0] for k in keys], color="#3659A2", height=0.6)
        a.set_yticks(v, [f"{k}  ·  {items[k][1]}" for k in keys], fontsize=8)
        a.set(xlim=(0, 1.04), xlabel=xlabel, title=title)
        a.invert_yaxis()

    models = {
        k.rsplit("/", 1)[1]: (v["ap"], v["n"])
        for k, v in m.items()
        if k.startswith("beemo_raw/pair_model/")
    }
    bars(axes[0, 0], models, "Генератор · Beemo", "AP")
    tasks = {
        k.rsplit("/", 1)[1]: (v["ap"], v["n"])
        for k, v in m.items()
        if k.startswith("beemo_raw/domain/")
    }
    bars(axes[0, 1], tasks, "Тип задания · Beemo", "AP")
    bands = ["< 200", "200–999", "1000–3499", "≥ 3500"]
    vals = [m["beemo_raw/chars/" + str(k)] for k in [0, 200, 1000, 3500]]
    bars(
        axes[1, 0],
        {k: (v["ap"], v["n"]) for k, v in zip(bands, vals)},
        "Длина в символах · Beemo",
        "AP",
    )
    bars(
        axes[1, 1],
        {TITLES[i]: (m[k]["recall"], m[k]["n_pos"]) for i, k in enumerate(SETS)},
        "Выборка · все источники",
        "Полнота",
    )
    save(split_fig, "slices")
    print(ci)


if __name__ == "__main__":
    main()
