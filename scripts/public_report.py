"""Recheck the official metrics and create the public comparison table."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from detector.experiment import NAMES
from evaluate import evaluate
from scripts.freeze_gpu import all_trials
from scripts.public_methods import DEST

FIELDS = "pr_auc roc_auc tpr_at_fpr_1pct f1 fpr tpr".split()


def tabulate():
    inputs = pd.read_parquet("public.parquet")
    expected = (
        NAMES
        + [t["name"] for t in all_trials()]
        + ["paired-bce", "paired-rank", "detector", "tfidf_oof", "official_fit"]
    )
    report = []
    for name in expected:
        p = DEST / (name + ".json")
        if not p.exists():
            print("pending", name)
            continue
        data = json.loads(p.read_text())
        preds = pd.read_csv(DEST / (name + ".csv"), dtype={"id": str}, float_precision="round_trip")
        assert list(preds.columns) == ["id", "score", "pred"] and inputs.id.equals(preds.id)
        assert np.isfinite(preds.score).all() and set(preds.pred) <= {0, 1}
        computed = evaluate(inputs, preds, n_boot=0)
        assert all(np.isclose(data[x], computed[x], atol=1e-10) for x in FIELDS), name
        protocol = {"tfidf_oof": "public_grouped_oof", "official_fit": "public_in_sample"}.get(
            name, "external"
        )
        report.append(
            [
                name,
                protocol,
                *[data[k] for k in FIELDS],
                data["by_lang"]["ru"]["pr_auc"],
                data["by_lang"]["en"]["pr_auc"],
            ]
        )
    with (DEST / "comparison.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["method", "protocol", *FIELDS, "ap_ru", "ap_en"])
        out.writerows(report)
    with Path("reports/public_table.tex").open("w") as f:
        for i, part in enumerate([report[: len(NAMES)], report[len(NAMES) :]]):
            print(
                r"\clearpage\section*{Приложение "
                + ("А. Признаки и модели Qwen" if not i else "Б. Энкодеры и контрольные расчёты")
                + "}",
                file=f,
            )
            print(
                r"\noindent Метрики на одних и тех же 4\,113 документах. Идентификаторы соответствуют строкам файла \texttt{comparison.csv}. Все значения получены функцией \texttt{evaluate} из предоставленного скрипта. В столбце TPR$_{1}$ указана полнота по ROC при FPR не более 1\,\%. Два последних столбца рассчитаны при рабочих порогах.\par\medskip",
                file=f,
            )
            print(
                r"\begingroup\small\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.16}\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule Метод & AP & ROC-AUC & TPR$_{1}$ & F1 & FPR & TPR\\\midrule",
                file=f,
            )
            for name, protocol, *values in part:
                if name in ["tfidf_oof", "detector", "mean"]:
                    print(r"\midrule", file=f)
                label = name.replace("_", r"\_")
                if name == "detector":
                    label = r"\textbf{detector}"
                print(
                    label
                    + " & "
                    + " & ".join(f"{z:.4f}".replace(".", ",") for z in values[:6])
                    + r"\\",
                    file=f,
                )
            print(r"\bottomrule\end{tabular*}\endgroup\par\medskip", file=f)
            print(
                (
                    r"Варианты char и word используют частоты фрагментов слов и целых слов. Вариант confounds учитывает длину, алфавит и оформление. Варианты window отличаются выбором фрагментов и способом объединения их оценок. Для judge использована Qwen2.5-0.5B-Instruct, для prob и векторных представлений --- Qwen2.5-0.5B. Для этих методов взяты первые 64 токена ограниченного по длине текста."
                    if not i
                    else r"Варианты frozen используют готовые представления, partial обновляют часть слоёв, full обновляют весь энкодер. В вариантах paired-bce и paired-rank использованы два окна. В итоговой модели их три. В двух нижних строках использована разметка публичной выборки. В первой из них прогноз для каждого сайта получен без его участия в обучении, во второй прогнозы получены на обучающих данных."
                ),
                file=f,
            )
    print("verified", len(report), "of", len(expected))
    return len(report) == len(expected)


if __name__ == "__main__":
    if not tabulate():
        raise SystemExit(1)
