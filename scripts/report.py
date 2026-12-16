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

from detector.data import (
    generated_dir,
    granite_model,
    pythia_model,
    qwen_instruct_model,
    qwen_small_model,
    read,
)
from detector.experiment import model_names, neural_models

figures_dir = Path("reports/figures")
figures_dir.mkdir(parents=True, exist_ok=True)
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


def save(plot_figure, chart_name):
    plot_figure.tight_layout()
    plot_figure.savefig(figures_dir / (chart_name + ".png"), bbox_inches="tight")
    plt.close(plot_figure)


def load(file_path):
    return json.loads(Path(file_path).read_text())


def table(file_path, document_rows):
    with open(file_path, "w", encoding="utf8", newline="") as output_stream:
        table_writer = csv.DictWriter(output_stream, fieldnames=document_rows[0].keys())
        table_writer.writeheader()
        table_writer.writerows(document_rows)


def main():
    test_rows = load("results/test.json")
    diagnostics = load("results/diagnostics.json")
    log_records = {model_name: load(f"experiments/{model_name}.json") for model_name in model_names}
    runtimes = list(read("experiments/neural-runtime.jsonl"))
    prediction_scores = []
    for model_name, trial_record in log_records.items():
        model_results = test_rows[model_name]
        test_metrics = model_results["test"]
        web_metrics = model_results["web_test"]
        category = "judge" if model_name == "judge" else "base" if model_name in neural_models else ""
        runtime_seconds = next(
            (
                cell_value
                for cell_value in reversed(runtimes)
                if cell_value["kind"] == category and cell_value["docs"] == 270
            ),
            None,
        )
        overhead = runtime_seconds["seconds"] if runtime_seconds else 0
        # Время включает чтение и запись NPZ.
        if category == "base" and model_name not in ("prob", "prob_style"):
            overhead -= runtime_seconds["likelihood_s"]
        file_path = Path("models") / (
            "last_block.pt" if model_name == "partial" else model_name + ".joblib"
        )
        prediction_scores.append(
            dict(
                model=model_name,
                val_ap=trial_record["val"]["ap"],
                web_dev_ap=trial_record["web_dev"]["ap"],
                val_en=trial_record["en"]["ap"],
                val_ru=trial_record["ru"]["ap"],
                val_f1=trial_record["val"]["f1"],
                val_tpr1=trial_record["val"]["tpr1"],
                lofo_qwen=trial_record.get("generator_family_Qwen", {}).get("ap"),
                lofo_pythia=trial_record.get("generator_family_Pythia", {}).get("ap"),
                test_ap=test_metrics["ap"],
                test_auc=test_metrics["auc"],
                test_tpr1=test_metrics["tpr1"],
                test_f1=test_metrics["f1"],
                ru_ap=model_results["ru"]["ap"],
                en_ap=model_results["en"]["ap"],
                unknown_ap=model_results["unknown"]["ap"],
                unknown_tpr1=model_results["unknown"]["tpr1"],
                web_test_ap=web_metrics["ap"],
                web_fpr=web_metrics["fpr"],
                web_tpr=web_metrics["recall"],
                web_f1=web_metrics["f1"],
                web_fp=web_metrics["fp"],
                web_tp=web_metrics["tp"],
                paraphrase_recall=model_results["paraphrase"]["recall"],
                fit_s=trial_record["fit_s"],
                test_head_s=model_results["head_s"],
                shared_path_s=overhead + model_results["head_s"],
                classifier_bytes=file_path.stat().st_size if file_path.exists() else 0,
                process_max_mib=max(
                    trial_record["peak_process_mib"],
                    runtime_seconds["peak_mib"] if runtime_seconds else 0,
                ),
                gpu=False,
            )
        )
    for model_results in prediction_scores:
        model_results["pareto_val_ap_time"] = not any(
            competing_result["val_ap"] >= model_results["val_ap"]
            and competing_result["shared_path_s"] <= model_results["shared_path_s"]
            and competing_result != model_results
            for competing_result in prediction_scores
        )
    table("results/summary.csv", prediction_scores)
    generator_names = []
    for generator_name in (qwen_small_model, qwen_instruct_model, pythia_model, granite_model):
        statistics = [
            next(read(generation_path))["stats"]
            for generation_path in sorted(generated_dir.glob(generator_name + "-*.jsonl"))
        ]
        elapsed_seconds = sum(trial_record["batch_s"] for trial_record in statistics)
        generator_names.append(
            dict(
                model=generator_name,
                raw=sum(trial_record["batch"] for trial_record in statistics),
                seconds=elapsed_seconds,
                tokens=sum(trial_record["tokens"] for trial_record in statistics),
                tokens_s=sum(trial_record["tokens"] for trial_record in statistics) / elapsed_seconds,
                max_mib=max(trial_record["peak_mib"] for trial_record in statistics),
                tokenize_s=sum(trial_record["tokenize_s"] for trial_record in statistics),
            )
        )
    table("results/generation.csv", generator_names)
    predictions_list = list(csv.DictReader(open("results/test_predictions.csv")))

    def get(model_name, source_dataset):
        document_rows = [
            prediction_record
            for prediction_record in predictions_list
            if prediction_record["split"] == source_dataset and prediction_record["model"] == model_name
        ]
        return np.array(
            [int(prediction_record["label"]) for prediction_record in document_rows]
        ), np.array([float(prediction_record["score"]) for prediction_record in document_rows])

    color_palette = {
        "hybrid": "#086b67",
        "char24": "#355399",
        "mean": "#ab570c",
        "prob": "#a0375e",
        "judge": "#777777",
        "partial": "#6d55a3",
    }
    plot_figure, plot_axes = plt.subplots(2, 3, figsize=(13, 7.3))
    for first_array, source_dataset, class_label in zip(
        plot_axes, ["test", "web_test"], ["Пары", "Веб"]
    ):
        for chart_model, plot_color in color_palette.items():
            true_labels, model_scores = get(chart_model, source_dataset)
            precision_values, test_metrics, unused_item = precision_recall_curve(
                true_labels, model_scores
            )
            trial_record, false_positive_rates, unused_item = roc_curve(
                true_labels, model_scores, drop_intermediate=False
            )
            first_array[0].step(
                test_metrics, precision_values, where="post", label=chart_model, c=plot_color, lw=1.6
            )
            for model_results in first_array[1:]:
                model_results.step(
                    trial_record, false_positive_rates, where="post", color=plot_color, lw=1.6
                )
        first_array[0].axhline(true_labels.mean(), c="black", ls=":", lw=0.8)
        first_array[0].set(xlabel="Полнота", ylabel="Точность", title=class_label + " · PR")
        first_array[1].set(xlabel="FPR", ylabel="TPR", title=class_label + " · ROC")
        first_array[2].set(xlabel="FPR", ylabel="TPR", title=class_label + " · малый FPR")
        first_array[2].axvline(0.01, color="black", ls=":", lw=0.8)
        for model_results in first_array:
            model_results.set(xlim=(-0.008, 1.01), ylim=(-0.02, 1.02))
        first_array[2].set_xlim(-0.001, 0.05)
    plot_axes[0, 0].legend(fontsize=8, loc="lower left", ncol=2)
    save(plot_figure, "curves")
    plot_figure, plot_axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for first_array, source_dataset, chart_title in zip(
        plot_axes, ["test", "web_test"], ["Пары", "Веб"]
    ):
        test_metrics = test_rows["hybrid"][source_dataset]
        true_labels, model_scores = get("hybrid", source_dataset)
        feature_matrix = np.array(
            [[test_metrics["tn"], test_metrics["fp"]], [test_metrics["fn"], test_metrics["tp"]]]
        )
        first_array[0].imshow(feature_matrix, cmap="GnBu")
        first_array[0].grid(False)
        for (row_index, item_index), cell_value in np.ndenumerate(feature_matrix):
            first_array[0].text(
                item_index,
                row_index,
                str(cell_value),
                ha="center",
                va="center",
                fontsize=16,
                color="white" if cell_value > feature_matrix.max() * 0.65 else "black",
            )
        first_array[0].set(
            xticks=[0, 1],
            yticks=[0, 1],
            xlabel="Прогноз",
            ylabel="Метка",
            title=chart_title + " · ошибки",
        )
        for class_label, plot_color, description in [(0, "#355399", "Человек"), (1, "#b44c19", "LLM")]:
            first_array[1].hist(
                model_scores[true_labels == class_label],
                bins=np.linspace(model_scores.min(), model_scores.max(), 18),
                alpha=0.63,
                color=plot_color,
                label=description,
            )
        first_array[1].axvline(test_metrics["threshold"], c="black", ls="--")
        first_array[1].set(title=chart_title + " · распределение", xlabel="Score", ylabel="Документы")
        first_array[1].legend()
        frequencies, calibrated_probabilities = calibration_curve(
            true_labels, expit(model_scores), n_bins=6, strategy="quantile"
        )
        first_array[2].plot([0, 1], [0, 1], "k:")
        first_array[2].plot(calibrated_probabilities, frequencies, "o-", c=color_palette["hybrid"])
        first_array[2].set(
            title=chart_title + " · калибровка",
            xlabel="Сигмоида score",
            ylabel="Доля LLM",
            xlim=(0, 1),
            ylim=(0, 1),
        )
    save(plot_figure, "scores")
    plot_figure, plot_axes = plt.subplots(2, 2, figsize=(11, 6.6))
    plot_axis = plot_axes[0, 0]
    plot_axis.plot(*np.array(diagnostics["learning"]).T, "o-", color="#086b67")
    plot_axis.set(title="Hybrid · валидация", ylabel="AP", xlabel="Исходные группы в train")
    plot_axis = plot_axes[0, 1]
    for cell_value in prediction_scores:
        plot_axis.scatter(
            cell_value["shared_path_s"],
            cell_value["val_ap"],
            c="#086b67" if cell_value["pareto_val_ap_time"] else "#9cabb4",
            s=30,
        )
        if cell_value["model"] in ("hybrid", "middle", "judge", "prob", "lexical", "char24"):
            plot_axis.annotate(
                cell_value["model"],
                (cell_value["shared_path_s"], cell_value["val_ap"]),
                xytext=(0, -12),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    plot_axis.set(
        xscale="log",
        title="Время на 270 строк · оценка",
        xlabel="Секунды с учётом общих признаков",
        ylabel="AP на val",
        ylim=(0.69, 0.96),
    )
    plot_axis = plot_axes[1, 0]
    model_results = test_rows["hybrid"]
    sample_values = [
        model_results["generator_" + model_name]["ap"]
        for model_name in (qwen_instruct_model, qwen_small_model, pythia_model, granite_model)
    ] + [model_results["ru"]["ap"], model_results["en"]["ap"]]
    plot_axis.bar(
        ["Q2.5", "Q3.5", "Pythia", "Granite", "RU", "EN"],
        sample_values,
        color=["#355399"] * 4 + ["#086b67"] * 2,
    )
    plot_axis.set(title="Генератор + все human или язык", ylabel="AP", ylim=(0, 1))
    plot_axis = plot_axes[1, 1]
    plot_color = load("results/cc_uncertainty.json")
    plot_axis.bar(
        ["200–539", "540–3500", "3501–9999", "≥10 000"],
        [cell_value[1] for cell_value in plot_color["length_check"].values()],
        color="#b44c19",
    )
    plot_axis.set(title="C4 · срабатывания по длине", ylabel="Доля", xlabel="Символы")
    save(plot_figure, "slices")
    crawl_rows = list(csv.DictReader(open("results/cc_share_cpu.csv")))
    trial_record = crawl_rows[0]
    plot_figure, plot_axes = plt.subplots(1, 2, figsize=(11, 4.6))
    topic_names = [
        test_metrics for test_metrics in crawl_rows if test_metrics["domain"].startswith("topic/")
    ]
    plot_axes[0].barh(
        [test_metrics["domain"][6:] for test_metrics in topic_names],
        [float(test_metrics["raw_share"]) for test_metrics in topic_names],
        color="#355399",
    )
    plot_axes[0].set(title="C4 · частота срабатываний", xlabel="Доля, апрель 2019")
    model_results = plot_axes[1]
    for item_index, (lookup_key, class_label, interval_bounds) in enumerate(
        [
            ("raw_share", "Сырая", plot_color["by_group"]["2019/en/ALL"]["raw_interval"]),
            (
                "corrected_share",
                "С поправкой",
                [float(trial_record[field_name]) for field_name in ("ci_low", "ci_high")],
            ),
        ]
    ):
        cell_value = float(trial_record[lookup_key])
        model_results.errorbar(
            item_index,
            cell_value,
            yerr=[[cell_value - interval_bounds[0]], [interval_bounds[1] - cell_value]],
            capsize=7,
            fmt="o",
            label=class_label,
            c=["#355399", "#b44c19"][item_index],
        )
    model_results.set(
        xticks=[0, 1],
        xticklabels=["Сырая", "С поправкой"],
        title="Единственный доступный год · 2019",
        ylabel="Доля с интервалом 95%",
        xlim=(-0.6, 1.6),
    )
    for class_id in (0, 1):
        model_results.axhline(class_id, color="k", ls=":", lw=0.9)
    save(plot_figure, "cc")


if __name__ == "__main__":
    main()
