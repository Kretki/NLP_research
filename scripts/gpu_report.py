import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detector.data import random_seed
from detector.metrics import metrics

output_dir = Path("results/gpu")
figure_dir = Path("reports/figures/gpu")
figure_dir.mkdir(parents=True, exist_ok=True)
selected_config = json.loads(Path("models/gpu/selected.json").read_text())
model_name = selected_config["name"]
dataset_names = ["fresh_phi", "fresh_ru", "fresh_web", "beemo_raw", "beemo_edited"]
chart_titles = ["Phi-4 · EN", "Qwen3 · RU", "Веб · Gold", "Beemo", "После правки"]
chart_colors = ["#006D77", "#3659A2", "#BB4322", "#8967A6", "#AE7320"]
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


def raw(file_path):
    with open(file_path) as input_stream:
        return list(csv.DictReader(input_stream))


def save(chart_figure, file_path):
    chart_figure.tight_layout(pad=1.6)
    chart_figure.savefig(figure_dir / (file_path + ".png"), dpi=160, bbox_inches="tight")
    plt.close(chart_figure)


def interval(document_rows, true_labels, score_values, random_seed_value):
    # Повторный отбор целых пар.
    random_generator = np.random.default_rng(random_seed_value)
    group_indices, document_groups = np.unique(
        [document_record["group"] for document_record in document_rows], return_inverse=True
    )
    sort_order = np.argsort(-score_values)
    end_positions = np.r_[np.where(np.diff(score_values[sort_order]) != 0)[0], len(true_labels) - 1]
    token_chunks = []
    for row_index in range(20):
        if len(group_indices) == len(document_rows):
            bootstrap_weights = np.empty((50, len(document_rows)), int)
            for class_id in (0, 1):
                class_count = int((true_labels == class_id).sum())
                bootstrap_weights[:, true_labels == class_id] = random_generator.multinomial(
                    class_count, np.full(class_count, 1 / class_count), size=50
                )
        else:
            bootstrap_weights = random_generator.multinomial(
                len(group_indices), np.full(len(group_indices), 1 / len(group_indices)), size=50
            )[:, document_groups]
        item_count = bootstrap_weights[:, sort_order].cumsum(axis=1)[:, end_positions]
        correct_count = (bootstrap_weights[:, sort_order] * true_labels[sort_order]).cumsum(axis=1)[
            :, end_positions
        ]
        recall_value = correct_count / correct_count[:, [-1]]
        precision_value = correct_count / np.maximum(item_count, 1)
        token_chunks.extend((np.diff(recall_value, axis=1, prepend=0) * precision_value).sum(1))
    return np.quantile(token_chunks, [0.025, 0.975]).tolist()


def main():
    model_metadata = json.loads((output_dir / (model_name + ".json")).read_text())
    document_rows = raw(output_dir / (model_name + ".csv"))
    error_records = []
    confidence_interval = {}
    chart_data, plot_axis = plt.subplots(1, 3, figsize=(14, 4.7))
    distribution_values, detail_axis = plt.subplots(2, 3, figsize=(13, 6.6))
    for dataset_index, dataset_name in enumerate(dataset_names):
        subset_rows = [
            recall_values for recall_values in document_rows if recall_values["split"] == dataset_name
        ]
        true_labels = np.array([int(recall_values["label"]) for recall_values in subset_rows])
        prediction_scores = np.array([float(recall_values["score"]) for recall_values in subset_rows])
        decision_threshold = selected_config["threshold"]
        assert (
            metrics(
                true_labels, prediction_scores, decision_threshold, selected_config["low_threshold"]
            )
            == model_metadata[dataset_name]
        )
        confidence_interval[dataset_name] = interval(
            subset_rows, true_labels, prediction_scores, random_seed + dataset_index
        )
        for class_label, predicted_class in [(0, 1), (1, 0)]:
            candidates = [
                recall_values
                for recall_values in subset_rows
                if int(recall_values["label"]) == class_label
                and int(recall_values["pred"]) == predicted_class
            ]
            error_records.extend(
                dict(recall_values, kind="FP" if predicted_class else "FN")
                for recall_values in sorted(
                    candidates,
                    key=lambda document_record: (
                        -abs(float(document_record["score"]) - decision_threshold)
                    ),
                )[:5]
            )
        error_records.extend(
            dict(recall_values, kind="border")
            for recall_values in sorted(
                subset_rows,
                key=lambda document_record: abs(float(document_record["score"]) - decision_threshold),
            )[:3]
        )
        precision_values, recall_values, unused_item = precision_recall_curve(
            true_labels, prediction_scores
        )
        false_positive_rates, true_positive_rates, unused_item = roc_curve(
            true_labels, prediction_scores
        )
        for plot_panel, horizontal_values, vertical_values in zip(
            plot_axis,
            [recall_values, false_positive_rates, false_positive_rates],
            [precision_values, true_positive_rates, true_positive_rates],
        ):
            plot_panel.step(
                horizontal_values,
                vertical_values,
                color=chart_colors[dataset_index],
                label=chart_titles[dataset_index],
                lw=1.6,
                where="post",
            )
        plot_panel = detail_axis.flat[dataset_index]
        bin_edges = np.linspace(-9, 9, 38)
        for class_label, class_color in [(0, "#006D77"), (1, "#C75123")]:
            plot_panel.hist(
                prediction_scores[true_labels == class_label],
                bins=bin_edges,
                weights=np.ones(sum(true_labels == class_label)) / sum(true_labels == class_label),
                alpha=0.7,
                color=class_color,
                label=["Люди", "LLM"][class_label],
            )
        plot_panel.axvline(decision_threshold, color="#232E38", ls="--")
        plot_panel.set_title(chart_titles[dataset_index])
        plot_panel.set_xlabel("Логит")
        plot_panel.set_ylabel("Доля внутри класса")
    plot_axis[0].set(title="Precision–Recall", xlabel="Полнота", ylabel="Точность")
    plot_axis[0].legend(frameon=False, fontsize=8)
    plot_axis[1].plot([0, 1], [0, 1], color="#999999", ls=":")
    plot_axis[1].set(title="ROC", xlabel="FPR", ylabel="TPR")
    plot_axis[2].set(
        title="Ложные тревоги до 5%", xlabel="FPR", ylabel="TPR", xlim=(0, 0.05), ylim=(0, 1)
    )
    plot_axis[2].axvline(0.01, color="#222222", ls=":")
    save(chart_data, "curves")
    detail_axis.flat[0].legend(frameon=False, fontsize=8)
    plot_panel = detail_axis.flat[5]
    plot_panel.grid(False)
    plot_panel.axis("off")
    plot_panel.set_title("По выбранному порогу")
    plot_panel.table(
        cellText=[
            [chart_titles[dataset_index]]
            + [model_metadata[dataset_name][count_field] for count_field in ("tn", "fp", "fn", "tp")]
            for dataset_index, dataset_name in enumerate(dataset_names)
        ],
        colLabels=["Набор", "TN", "FP", "FN", "TP"],
        colWidths=[0.40, 0.15, 0.15, 0.15, 0.15],
        cellLoc="center",
        bbox=[0, 0.1, 1, 0.8],
    )
    save(distribution_values, "scores")
    (output_dir / "ap_intervals.json").write_text(json.dumps(confidence_interval, indent=2))
    with (output_dir / "errors.csv").open("w") as false_positive_rates:
        csv_writer = csv.DictWriter(false_positive_rates, fieldnames=error_records[0])
        csv_writer.writeheader()
        csv_writer.writerows(error_records)
    chart_figure, plot_axis = plt.subplots(1, 2, figsize=(11, 4.5))
    validation_table = raw(output_dir / "validation.csv")
    for row_index, horizontal_values in enumerate(validation_table):
        plot_panel, decision_score = (
            float(horizontal_values["score_s"]),
            float(horizontal_values["objective"]),
        )
        plot_axis[0].scatter(
            plot_panel,
            decision_score,
            color="#B14326" if horizontal_values["pareto"] == "True" else "#006D77",
        )
        if row_index < 4:
            plot_axis[0].annotate(
                str(row_index + 1),
                (plot_panel, decision_score),
                xytext=(4, 4),
                textcoords="offset points",
            )
    plot_axis[0].set(
        xlabel="Секунды на 294 документа", ylabel="Взвешенная AP", title="Валидация и стоимость"
    )
    for row_index, horizontal_values in enumerate(validation_table[:3]):
        training_history = json.loads(
            Path("experiments/gpu/" + horizontal_values["model"] + ".json").read_text()
        )["history"]
        plot_axis[1].plot(
            [field_value["epoch"] for field_value in training_history],
            [field_value["metrics"]["objective"] for field_value in training_history],
            color=chart_colors[row_index],
            marker="o",
            label=horizontal_values["model"],
        )
    plot_axis[1].set(
        title="Валидация по эпохам", xlabel="Эпоха", ylabel="Взвешенная AP", xticks=[1, 2, 3, 4]
    )
    plot_axis[1].legend(frameon=False, fontsize=8)
    save(chart_figure, "training")
    chart_figure, plot_axis = plt.subplots(1, 2, figsize=(11, 4))
    crawl_rows = raw(output_dir / "cc_share.csv")
    metadata = json.loads((output_dir / "cc_uncertainty.json").read_text())["groups"]
    for row_index, language_code in enumerate(["en", "ru"]):
        data_items = [
            crawl_record
            for crawl_record in crawl_rows
            if crawl_record["domain"] == "ALL" and crawl_record["lang"] == language_code
        ]
        input_sequence = [int(annual_record["year"]) for annual_record in data_items]
        interval_bounds = (
            np.array(
                [
                    metadata[f"{chart_year}/{language_code}/ALL"]["raw_interval"]
                    for chart_year in input_sequence
                ]
            )
            * 100
        )
        plot_axis[row_index].plot(
            input_sequence,
            [100 * float(recall_values["raw_share"]) for recall_values in data_items],
            marker="o",
            color=chart_colors[row_index],
        )
        plot_axis[row_index].fill_between(
            input_sequence,
            interval_bounds[:, 0],
            interval_bounds[:, 1],
            color=chart_colors[row_index],
            alpha=0.16,
        )
        plot_axis[row_index].set(
            title=language_code.upper() + " · доля срабатываний",
            ylabel="Документы, %",
            xlabel="Год обхода",
            xticks=input_sequence,
        )
    save(chart_figure, "cc")
    split_fig, plot_axes = plt.subplots(2, 2, figsize=(12, 8.5))

    def bars(bar_axis, data_items, chart_title, axis_label):
        lookup_keys = list(data_items)
        bar_positions = np.arange(len(lookup_keys))
        bar_axis.barh(
            bar_positions,
            [data_items[field_name][0] for field_name in lookup_keys],
            color="#3659A2",
            height=0.6,
        )
        bar_axis.set_yticks(
            bar_positions,
            [f"{field_name}  ·  {data_items[field_name][1]}" for field_name in lookup_keys],
            fontsize=8,
        )
        bar_axis.set(xlim=(0, 1.04), xlabel=axis_label, title=chart_title)
        bar_axis.invert_yaxis()

    model_collection = {
        dataset_name.rsplit("/", 1)[1]: (field_value["ap"], field_value["n"])
        for dataset_name, field_value in model_metadata.items()
        if dataset_name.startswith("beemo_raw/pair_model/")
    }
    bars(plot_axes[0, 0], model_collection, "Генератор · Beemo", "AP")
    task_names = {
        dataset_name.rsplit("/", 1)[1]: (field_value["ap"], field_value["n"])
        for dataset_name, field_value in model_metadata.items()
        if dataset_name.startswith("beemo_raw/domain/")
    }
    bars(plot_axes[0, 1], task_names, "Тип задания · Beemo", "AP")
    score_bands = ["< 200", "200–999", "1000–3499", "≥ 3500"]
    sample_values = [
        model_metadata["beemo_raw/chars/" + str(dataset_name)] for dataset_name in [0, 200, 1000, 3500]
    ]
    bars(
        plot_axes[1, 0],
        {
            dataset_name: (field_value["ap"], field_value["n"])
            for dataset_name, field_value in zip(score_bands, sample_values)
        },
        "Длина в символах · Beemo",
        "AP",
    )
    bars(
        plot_axes[1, 1],
        {
            chart_titles[row_index]: (
                model_metadata[dataset_name]["recall"],
                model_metadata[dataset_name]["n_pos"],
            )
            for row_index, dataset_name in enumerate(dataset_names)
        },
        "Выборка · все источники",
        "Полнота",
    )
    save(split_fig, "slices")
    print(confidence_interval)


if __name__ == "__main__":
    main()
