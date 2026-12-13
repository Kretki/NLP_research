"""Rebuild presentation tables and figures without touching models or test predictions."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from detector.data import GEN, IBM, PYTH, Q2, QW, read
from detector.experiment import NAMES, NEURAL

D = Path("reports/figures")
D.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.alpha": 0.21,
        "axes.axisbelow": True,
        "figure.dpi": 135,
    }
)


def save(f, name):
    f.tight_layout()
    f.savefig(D / (name + ".png"), bbox_inches="tight")
    plt.close(f)


def load(p):
    return json.loads(Path(p).read_text())


def table(path, rows):
    with open(path, "w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def main():
    test = load("results/test.json")
    diag = load("results/diagnostics.json")
    logs = {n: load(f"experiments/{n}.json") for n in NAMES}
    runtimes = list(read("experiments/neural-runtime.jsonl"))
    scores = []
    for n, x in logs.items():
        a = test[n]
        r = a["test"]
        w = a["web_test"]
        category = "judge" if n == "judge" else "base" if n in NEURAL else ""
        runtime = next(
            (v for v in reversed(runtimes) if v["kind"] == category and v["docs"] == 270), None
        )
        overhead = runtime["seconds"] if runtime else 0
        # The base run shares its representations and likelihood head. Exclude the measured
        # likelihood pass for encoders. Includes npz IO, so not an isolated throughput benchmark.
        if category == "base" and n not in ("prob", "prob_style"):
            overhead -= runtime["likelihood_s"]
        path = Path("models") / ("last_block.pt" if n == "partial" else n + ".joblib")
        scores.append(
            dict(
                model=n,
                val_ap=x["val"]["ap"],
                web_dev_ap=x["web_dev"]["ap"],
                val_en=x["en"]["ap"],
                val_ru=x["ru"]["ap"],
                val_f1=x["val"]["f1"],
                val_tpr1=x["val"]["tpr1"],
                lofo_qwen=x.get("generator_family_Qwen", {}).get("ap"),
                lofo_pythia=x.get("generator_family_Pythia", {}).get("ap"),
                test_ap=r["ap"],
                test_auc=r["auc"],
                test_tpr1=r["tpr1"],
                test_f1=r["f1"],
                ru_ap=a["ru"]["ap"],
                en_ap=a["en"]["ap"],
                unknown_ap=a["unknown"]["ap"],
                unknown_tpr1=a["unknown"]["tpr1"],
                web_test_ap=w["ap"],
                web_fpr=w["fpr"],
                web_tpr=w["recall"],
                web_f1=w["f1"],
                web_fp=w["fp"],
                web_tp=w["tp"],
                paraphrase_recall=a["paraphrase"]["recall"],
                fit_s=x["fit_s"],
                test_head_s=a["head_s"],
                shared_path_s=overhead + a["head_s"],
                classifier_bytes=path.stat().st_size if path.exists() else 0,
                process_max_mib=max(x["peak_process_mib"], runtime["peak_mib"] if runtime else 0),
                gpu=False,
            )
        )
    for a in scores:
        a["pareto_val_ap_time"] = not any(
            b["val_ap"] >= a["val_ap"] and b["shared_path_s"] <= a["shared_path_s"] and b != a
            for b in scores
        )
    table("results/summary.csv", scores)
    gens = []
    for model in (QW, Q2, PYTH, IBM):
        stats = [next(read(p))["stats"] for p in sorted(GEN.glob(model + "-*.jsonl"))]
        secs = sum(x["batch_s"] for x in stats)
        gens.append(
            dict(
                model=model,
                raw=sum(x["batch"] for x in stats),
                seconds=secs,
                tokens=sum(x["tokens"] for x in stats),
                tokens_s=sum(x["tokens"] for x in stats) / secs,
                max_mib=max(x["peak_mib"] for x in stats),
                tokenize_s=sum(x["tokenize_s"] for x in stats),
            )
        )
    table("results/generation.csv", gens)
    preds = list(csv.DictReader(open("results/test_predictions.csv")))

    def get(n, ds):
        rows = [x for x in preds if x["split"] == ds and x["model"] == n]
        return np.array([int(x["label"]) for x in rows]), np.array([float(x["score"]) for x in rows])

    palette = {
        "hybrid": "#086b67",
        "char24": "#355399",
        "mean": "#ab570c",
        "prob": "#a0375e",
        "judge": "#777777",
        "partial": "#6d55a3",
    }
    f, axes = plt.subplots(2, 3, figsize=(13, 7.3))
    for aa, ds, label in zip(axes, ["test", "web_test"], ["Пары", "Веб"]):
        for name, c in palette.items():
            y, z = get(name, ds)
            p, r, _ = precision_recall_curve(y, z)
            x, s, _ = roc_curve(y, z, drop_intermediate=False)
            aa[0].step(r, p, where="post", label=name, c=c, lw=1.6)
            for a in aa[1:]:
                a.step(x, s, where="post", color=c, lw=1.6)
        aa[0].axhline(y.mean(), c="black", ls=":", lw=0.8)
        aa[0].set(xlabel="Полнота", ylabel="Точность", title=label + " · PR")
        aa[1].set(xlabel="FPR", ylabel="TPR", title=label + " · ROC")
        aa[2].set(xlabel="FPR", ylabel="TPR", title=label + " · малый FPR")
        aa[2].axvline(0.01, color="black", ls=":", lw=0.8)
        for a in aa:
            a.set(xlim=(-0.008, 1.01), ylim=(-0.02, 1.02))
        aa[2].set_xlim(-0.001, 0.05)
    axes[0, 0].legend(fontsize=8, loc="lower left", ncol=2)
    save(f, "curves")
    f, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for aa, ds, title in zip(axes, ["test", "web_test"], ["Пары", "Веб"]):
        r = test["hybrid"][ds]
        y, z = get("hybrid", ds)
        mat = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        aa[0].imshow(mat, cmap="GnBu")
        aa[0].grid(False)
        for (i, j), v in np.ndenumerate(mat):
            aa[0].text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                fontsize=16,
                color="white" if v > mat.max() * 0.65 else "black",
            )
        aa[0].set(
            xticks=[0, 1], yticks=[0, 1], xlabel="Прогноз", ylabel="Метка", title=title + " · ошибки"
        )
        for label, c, desc in [(0, "#355399", "Человек"), (1, "#b44c19", "LLM")]:
            aa[1].hist(
                z[y == label], bins=np.linspace(z.min(), z.max(), 18), alpha=0.63, color=c, label=desc
            )
        aa[1].axvline(r["threshold"], c="black", ls="--")
        aa[1].set(title=title + " · распределение", xlabel="Score", ylabel="Документы")
        aa[1].legend()
        freq, pr = calibration_curve(y, expit(z), n_bins=6, strategy="quantile")
        aa[2].plot([0, 1], [0, 1], "k:")
        aa[2].plot(pr, freq, "o-", c=palette["hybrid"])
        aa[2].set(
            title=title + " · калибровка",
            xlabel="Сигмоида score",
            ylabel="Доля LLM",
            xlim=(0, 1),
            ylim=(0, 1),
        )
    save(f, "scores")
    f, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    ax = axes[0, 0]
    ax.plot(*np.array(diag["learning"]).T, "o-", color="#086b67")
    ax.set(title="Hybrid · валидация", ylabel="AP", xlabel="Исходные группы в train")
    ax = axes[0, 1]
    for v in scores:
        ax.scatter(
            v["shared_path_s"], v["val_ap"], c="#086b67" if v["pareto_val_ap_time"] else "#9cabb4", s=30
        )
        if v["model"] in ("hybrid", "middle", "judge", "prob", "lexical", "char24"):
            ax.annotate(
                v["model"],
                (v["shared_path_s"], v["val_ap"]),
                xytext=(0, -12),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set(
        xscale="log",
        title="Время на 270 строк · оценка",
        xlabel="Секунды с учётом общих признаков",
        ylabel="AP на val",
        ylim=(0.69, 0.96),
    )
    ax = axes[1, 0]
    a = test["hybrid"]
    vals = [a["generator_" + n]["ap"] for n in (Q2, QW, PYTH, IBM)] + [a["ru"]["ap"], a["en"]["ap"]]
    ax.bar(
        ["Q2.5", "Q3.5", "Pythia", "Granite", "RU", "EN"], vals, color=["#355399"] * 4 + ["#086b67"] * 2
    )
    ax.set(title="Генератор + все human или язык", ylabel="AP", ylim=(0, 1))
    ax = axes[1, 1]
    c = load("results/cc_uncertainty.json")
    ax.bar(
        ["200–539", "540–3500", "3501–9999", "≥10 000"],
        [v[1] for v in c["length_check"].values()],
        color="#b44c19",
    )
    ax.set(title="C4 · срабатывания по длине", ylabel="Доля", xlabel="Символы")
    save(f, "slices")
    cc = list(csv.DictReader(open("results/cc_share_cpu.csv")))
    x = cc[0]
    f, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    topics = [r for r in cc if r["domain"].startswith("topic/")]
    axes[0].barh(
        [r["domain"][6:] for r in topics], [float(r["raw_share"]) for r in topics], color="#355399"
    )
    axes[0].set(title="C4 · частота срабатываний", xlabel="Доля, апрель 2019")
    a = axes[1]
    for j, (key, label, bounds) in enumerate(
        [
            ("raw_share", "Сырая", c["by_group"]["2019/en/ALL"]["raw_interval"]),
            ("corrected_share", "С поправкой", [float(x[k]) for k in ("ci_low", "ci_high")]),
        ]
    ):
        v = float(x[key])
        a.errorbar(
            j,
            v,
            yerr=[[v - bounds[0]], [bounds[1] - v]],
            capsize=7,
            fmt="o",
            label=label,
            c=["#355399", "#b44c19"][j],
        )
    a.set(
        xticks=[0, 1],
        xticklabels=["Сырая", "С поправкой"],
        title="Единственный доступный год · 2019",
        ylabel="Доля с интервалом 95%",
        xlim=(-0.6, 1.6),
    )
    for h in (0, 1):
        a.axhline(h, color="k", ls=":", lw=0.9)
    save(f, "cc")


if __name__ == "__main__":
    main()
