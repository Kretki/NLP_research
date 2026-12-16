"""Проверка метрик и сборка сравнительной таблицы."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from detector.experiment import model_names
from evaluate import evaluate
from scripts.freeze_gpu import all_trials
from scripts.public_methods import output_dir

metric_fields = "pr_auc roc_auc tpr_at_fpr_1pct f1 fpr tpr".split()


def tabulate():
    model_inputs = pd.read_parquet("public.parquet")
    expected = (
        model_names
        + [trial_name["name"] for trial_name in all_trials()]
        + ["paired-bce", "paired-rank", "detector", "tfidf_oof", "official_fit"]
    )
    report_data = []
    for model_name in expected:
        prediction_path = output_dir / (model_name + ".json")
        if not prediction_path.exists():
            print("pending", model_name)
            continue
        input_data = json.loads(prediction_path.read_text())
        predictions_list = pd.read_csv(
            output_dir / (model_name + ".csv"), dtype={"id": str}, float_precision="round_trip"
        )
        assert list(predictions_list.columns) == ["id", "score", "pred"] and model_inputs.id.equals(
            predictions_list.id
        )
        assert np.isfinite(predictions_list.score).all() and set(predictions_list.pred) <= {0, 1}
        computed = evaluate(model_inputs, predictions_list, bootstrap_count=0)
        assert all(
            np.isclose(input_data[field_name], computed[field_name], atol=1e-10)
            for field_name in metric_fields
        ), model_name
        protocol = {"tfidf_oof": "public_grouped_oof", "official_fit": "public_in_sample"}.get(
            model_name, "external"
        )
        report_data.append(
            [
                model_name,
                protocol,
                *[input_data[field_name] for field_name in metric_fields],
                input_data["by_lang"]["ru"]["pr_auc"],
                input_data["by_lang"]["en"]["pr_auc"],
            ]
        )
    with (output_dir / "comparison.csv").open("w") as output_stream:
        csv_writer = csv.writer(output_stream)
        csv_writer.writerow(["method", "protocol", *metric_fields, "ap_ru", "ap_en"])
        csv_writer.writerows(report_data)
    with Path("reports/public_table.tex").open("w") as output_stream:
        for row_index, data_partition in enumerate(
            [report_data[: len(model_names)], report_data[len(model_names) :]]
        ):
            print(
                r"\clearpage\section*{Приложение "
                + (
                    "А. Признаки и модели Qwen"
                    if not row_index
                    else "Б. Энкодеры и контрольные расчёты"
                )
                + "}",
                file=output_stream,
            )
            print(
                r"\noindent Метрики на одних и тех же 4\,113 документах. Идентификаторы соответствуют строкам файла \texttt{comparison.csv}. Все значения получены функцией \texttt{evaluate} из предоставленного скрипта. В столбце TPR$_{1}$ указана полнота по ROC при FPR не более 1\,\%. Два последних столбца рассчитаны при рабочих порогах.\par\medskip",
                file=output_stream,
            )
            print(
                r"\begingroup\small\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.16}\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule Метод & AP & ROC-AUC & TPR$_{1}$ & F1 & FPR & TPR\\\midrule",
                file=output_stream,
            )
            for model_name, protocol, *data_values in data_partition:
                if model_name in ["tfidf_oof", "detector", "mean"]:
                    print(r"\midrule", file=output_stream)
                class_label = model_name.replace("_", r"\_")
                if model_name == "detector":
                    class_label = r"\textbf{detector}"
                print(
                    class_label
                    + " & "
                    + " & ".join(
                        f"{metric_value:.4f}".replace(".", ",") for metric_value in data_values[:6]
                    )
                    + r"\\",
                    file=output_stream,
                )
            print(r"\bottomrule\end{tabular*}\endgroup\par\medskip", file=output_stream)
            print(
                (
                    r"Варианты char и word используют частоты фрагментов слов и целых слов. Вариант confounds учитывает длину, алфавит и оформление. Варианты window отличаются выбором фрагментов и способом объединения их оценок. Для judge использована Qwen2.5-0.5B-Instruct, для prob и векторных представлений --- Qwen2.5-0.5B. Для этих методов взяты первые 64 токена ограниченного по длине текста."
                    if not row_index
                    else r"Варианты frozen используют готовые представления, partial обновляют часть слоёв, full обновляют весь энкодер. В вариантах paired-bce и paired-rank использованы два окна. В итоговой модели их три. В двух нижних строках использована разметка публичной выборки. В первой из них прогноз для каждого сайта получен без его участия в обучении, во второй прогнозы получены на обучающих данных."
                ),
                file=output_stream,
            )
    print("verified", len(report_data), "of", len(expected))
    return len(report_data) == len(expected)


if __name__ == "__main__":
    if not tabulate():
        raise SystemExit(1)
