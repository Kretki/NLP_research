"""Парное сравнение AP с повторным отбором сайтов."""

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
from scripts.corpus import dataset_dir, training_config

output_dir = Path("results/detector")
figure_dir = Path("reports/figures")


def table(file_path):
    with open(file_path) as input_stream:
        return list(csv.DictReader(input_stream))


def bootstrap(
    true_labels,
    reference_scores,
    candidate_scores,
    document_group,
    random_seed_value,
    repeat_count=3000,
):
    document_groups, unique_groups = np.unique(document_group, return_inverse=True)
    random_generator = np.random.default_rng(random_seed_value)
    group_count = len(document_groups)
    bootstrap_draws = random_generator.multinomial(
        group_count, [1 / group_count] * group_count, size=repeat_count
    )[:, unique_groups]
    valid_mask = ((bootstrap_draws @ true_labels) > 0) & ((bootstrap_draws @ (1 - true_labels)) > 0)
    bootstrap_draws = bootstrap_draws[valid_mask]

    def aps(prediction_scores):
        sort_order = np.argsort(-prediction_scores)
        endpoints = np.r_[np.diff(prediction_scores[sort_order]) != 0, True]
        positive = (bootstrap_draws[:, sort_order] * true_labels[sort_order]).cumsum(1)[:, endpoints]
        total_count = bootstrap_draws[:, sort_order].cumsum(1)[:, endpoints]
        return (np.diff(positive, axis=1, prepend=0) * positive / np.maximum(total_count, 1)).sum(
            1
        ) / positive[:, -1]

    first_array, second_array = aps(reference_scores), aps(candidate_scores)

    def interval(bootstrap_values):
        return np.quantile(bootstrap_values, [0.025, 0.975]).tolist()

    return dict(
        valid=len(first_array),
        sites=group_count,
        reference=interval(first_array),
        detector=interval(second_array),
        change=interval(second_array - first_array),
        delta=average_precision_score(true_labels, candidate_scores)
        - average_precision_score(true_labels, reference_scores),
    )


def analyze():
    figure_dir.mkdir(parents=True, exist_ok=True)
    initial_value, updated_value = [
        table(output_dir / (class_id + ".csv")) for class_id in ("reference", "detector")
    ]
    assert [(document_record["split"], document_record["id"]) for document_record in initial_value] == [
        (document_record["split"], document_record["id"]) for document_record in updated_value
    ]
    partial_scores = Path("experiments/detector/partial.csv")
    if partial_scores.exists():
        source_records = table(partial_scores)
        assert updated_value[: len(source_records)] == source_records
        print("replayed partial export", len(source_records))
    plot_color = ["#67758b", "#00766c"]
    chart_figure, plot_axis = plt.subplots(3, 3, figsize=(11, 9), layout="constrained")
    statistics = {}
    for row_index, (model_name, description) in enumerate(
        [("ru_phi", "Phi-4 · RU"), ("en_phi", "Phi-4 · EN"), ("web", "Публикации · EN")]
    ):
        reference_rows, candidate_rows = [
            [
                document_record
                for document_record in document_rows
                if document_record["split"] == model_name
            ]
            for document_rows in [initial_value, updated_value]
        ]
        baseline_scores, comparison_scores = [
            np.array([float(document_record["score"]) for document_record in document_rows])
            for document_rows in (reference_rows, candidate_rows)
        ]
        true_labels = np.array([int(document_record["label"]) for document_record in candidate_rows])
        document_groups = [document_record["group"] for document_record in candidate_rows]
        statistics[model_name] = bootstrap(
            true_labels, baseline_scores, comparison_scores, document_groups, training_config["seed"]
        )
        sample_lengths = np.array(
            [int(document_record["length"]) for document_record in candidate_rows]
        )
        statistics[model_name].update(
            length_ap=average_precision_score(true_labels, sample_lengths),
            inverse_length_ap=average_precision_score(true_labels, -sample_lengths),
            median_human=float(np.median(sample_lengths[true_labels == 0])),
            median_llm=float(np.median(sample_lengths[true_labels == 1])),
        )
        precision_axis, roc_axis, score_axis = plot_axis[row_index]
        for score_series, line_color, series_name in zip(
            [baseline_scores, comparison_scores], plot_color, ["reference", "detector"], strict=True
        ):
            precision_value, recall_values, unused_item = precision_recall_curve(
                true_labels, score_series
            )
            false_positive_rate, true_positive_rate, unused_item = roc_curve(
                true_labels, score_series, drop_intermediate=False
            )
            precision_axis.step(
                recall_values,
                precision_value,
                where="post",
                lw=1.8,
                color=line_color,
                label=f"{series_name}   AP {average_precision_score(true_labels, score_series):.3f}",
            )
            roc_axis.step(
                false_positive_rate,
                true_positive_rate,
                where="post",
                color=line_color,
                lw=1.8,
                label=series_name,
            )
        precision_axis.set(
            xlim=(0, 1.01),
            ylim=(0, 1.04),
            xlabel="Полнота",
            ylabel="Точность",
            title=description + f"   ·   n={len(true_labels)}",
        )
        precision_axis.legend(loc="lower left", fontsize=9)
        roc_axis.set(
            xlim=(-0.003, 0.1), ylim=(0, 1.04), xlabel="FPR", ylabel="TPR", title="ROC при малом FPR"
        )
        roc_axis.axvline(0.01, color="#bc6346", ls="--")
        roc_axis.set_xticks([0.0, 0.01, 0.04, 0.07, 0.10])
        bin_edges = np.linspace(comparison_scores.min() - 0.2, comparison_scores.max() + 0.2, 21)
        for class_id, line_color, class_name in zip(
            [0, 1], ["#687298", "#00877a"], ["Архив", "LLM"], strict=True
        ):
            score_axis.hist(
                comparison_scores[true_labels == class_id],
                bins=bin_edges,
                color=line_color,
                alpha=0.72,
                label=class_name,
            )
        score_axis.axvline(1.0, color="#bc6346", ls="--")
        score_axis.set(title="Распределение оценок", xlabel="Score", ylabel="Документы")
        score_axis.legend(fontsize=9)
        for data_item in plot_axis[row_index]:
            data_item.spines[["top", "right"]].set_visible(False)
            data_item.grid(alpha=0.14)
    chart_figure.savefig(figure_dir / "quality_holdout.png", dpi=150)
    plt.close(chart_figure)
    (output_dir / "paired_bootstrap.json").write_text(json.dumps(statistics, indent=2))
    print(statistics)
    error_groups = [
        "ru_phi",
        "en_phi",
        "web",
        "ru_archive",
        "en_archive",
        "reg_previous_paraphrase",
        "reg_beemo_edited",
    ]
    error_records = []
    for document_group in error_groups:
        data_subset = [
            document_record
            for document_record in updated_value
            if document_record["split"] == document_group
        ]
        for data_kind in ["FP", "FN", "boundary"]:
            filtered = [
                document_record
                for document_record in data_subset
                if data_kind == "boundary"
                or (
                    document_record["pred"] != document_record["label"]
                    and document_record["pred"] == ("1" if data_kind == "FP" else "0")
                )
            ]
            error_records += [
                dict(document_record, kind=data_kind)
                for document_record in sorted(
                    filtered,
                    key=lambda document_record: abs(float(document_record["score"]) - 1),
                    reverse=data_kind != "boundary",
                )[:5]
            ]
    with (output_dir / "errors.csv").open("w") as output_stream:
        summary_writer = csv.DictWriter(output_stream, fieldnames=list(error_records[0]))
        summary_writer.writeheader()
        summary_writer.writerows(error_records)
    report_data = {}
    for language_code in ["ru", "en"]:
        document_rows = [
            document_record
            for document_record in read(dataset_dir / "final.jsonl")
            if document_record["lang"] == language_code
            and document_record["split"] == "test"
            and document_record["label"]
        ]
        lookup_index = {
            document_record["id"]: int(document_record["pred"])
            for document_record in updated_value
            if document_record["split"] == language_code + "_phi"
        }
        for series_name, lower_bound, upper_bound in [
            ("low", 0, 0.35),
            ("middle", 0.35, 0.65),
            ("high", 0.65, 1.0),
        ]:
            detection_flags = [
                lookup_index[document_record["id"]]
                for document_record in document_rows
                if lower_bound <= document_record["similarity"] < upper_bound
            ]
            report_data[language_code + "_" + series_name] = dict(
                n=len(detection_flags),
                tp=sum(detection_flags),
                ci=ci(sum(detection_flags), len(detection_flags)),
            )
    (output_dir / "similarity.json").write_text(json.dumps(report_data, indent=2))
    print(report_data)
    print(
        Counter(
            document_record["lang"]
            for document_record in read(dataset_dir / "train.jsonl")
            if document_record["split"] == "train"
        )
    )


def curves():
    chart_figure, plot_axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for category_tag, curve_color, description in [
        ("bce", "#984921", "BCE"),
        ("rank", "#5366ab", "BCE + пары"),
        ("rank3", "#097868", "Пары, 3 окна"),
    ]:
        benchmark_runs = json.loads(Path(f"experiments/detector/{category_tag}.json").read_text())[
            "history"
        ]
        plot_axes[0].plot(
            [document_record["epoch"] for document_record in benchmark_runs],
            [document_record["objective"] for document_record in benchmark_runs],
            color=curve_color,
            label=description,
            marker="o",
        )
    plot_axes[0].set(title="Выбор модели", ylabel="Взвешенная AP", xlabel="Эпоха", xticks=[1, 2, 3, 4])
    plot_axes[0].legend(fontsize=8, loc="lower center")
    for panel_index, curve_color in enumerate(["#67758b", "#00766c"]):
        compared_model = ["reference", "detector"][panel_index]
        statistics = json.loads((output_dir / (compared_model + ".json")).read_text())
        dataset_splits = ["ru_phi", "en_phi", "web", "reg_beemo_edited"]
        plot_axes[1].bar(
            np.arange(4) + panel_index * 0.38,
            [statistics[dataset_name]["recall"] for dataset_name in dataset_splits],
            width=0.37,
            color=curve_color,
            label=compared_model,
        )
    plot_axes[1].set(
        title="Полнота на рабочем пороге",
        xticks=np.arange(4) + 0.19,
        xticklabels=["RU", "EN", "Сайты", "Правка"],
        ylim=(0, 1.05),
    )
    plot_axes[1].legend(fontsize=9)
    crawl_rows = table(output_dir / "cc_share.csv")
    for language_code, curve_color in [("ru", "#5366ab"), ("en", "#097868")]:
        data_subset = [
            document_record
            for document_record in crawl_rows
            if document_record["lang"] == language_code and document_record["domain"] == "ALL"
        ]
        plot_axes[2].plot(
            [int(document_record["year"]) for document_record in data_subset],
            [100 * float(document_record["raw_share"]) for document_record in data_subset],
            marker="o",
            color=curve_color,
            label=language_code.upper(),
        )
    plot_axes[2].set(
        title="Срабатывания на CC", ylabel="Доля документов, %", xlabel="Год обхода", ylim=(0, None)
    )
    plot_axes[2].legend(fontsize=9)
    for plot_axis in plot_axes:
        plot_axis.spines[["top", "right"]].set_visible(False)
        plot_axis.grid(axis="y", alpha=0.14)
    chart_figure.savefig(figure_dir / "training_holdout.png", dpi=150)
    plt.close(chart_figure)


if __name__ == "__main__":
    analyze()
    curves()
