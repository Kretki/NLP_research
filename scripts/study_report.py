"""Таблицы и графики по готовым прогнозам."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from scripts.study_data import dataset_dir, domain, read, results_dir
from scripts.study_metrics import metrics


def main():
    input_data = pd.read_parquet("public.parquet")
    site_names = set(
        domain(recall_values["source_url"])
        for recall_values in read("data/processed/dataset.jsonl")
        if recall_values["split"] == "train"
    )
    selected_mask = ~input_data.url.map(domain).isin(site_names)
    document_rows = []
    for random_seed_value in [2721, 9517]:
        for run_mode in ["strict", "f1"]:
            prediction_table = pd.read_csv(
                dataset_dir / f"oof-{random_seed_value}-{run_mode}.csv", dtype={"id": str}
            )
            assert list(prediction_table.id) == list(input_data.id)
            document_rows.append(
                dict(
                    seed=random_seed_value,
                    mode=run_mode,
                    **metrics(
                        input_data.label[selected_mask], prediction_table.score[selected_mask], 1
                    ),
                )
            )
    pd.DataFrame(document_rows).to_csv(results_dir / "disjoint_public.csv", index=False)
    oof_scores = pd.read_csv(results_dir / "public_stack.csv")
    summary_rows = (
        oof_scores[oof_scores.slice == "all"]
        .groupby("mode")[
            [
                "ap",
                "auc",
                "tpr1",
                "tpr05",
                "f1",
                "fpr",
                "recall",
                "precision",
                "p50",
                "p100",
                "p200",
                "p500",
            ]
        ]
        .mean()
    )
    summary_rows.to_csv(results_dir / "summary.csv")
    print(summary_rows.round(4))
    chart_figure, plot_axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    baseline_predictions = np.load(dataset_dir / "oof-2721.npz")
    prediction_scores = pd.read_csv(dataset_dir / "oof-2721-strict.csv").score
    for model_name, model_scores, line_color in [
        ("TF-IDF", baseline_predictions["lex_raw"][:, 0], "#9c5e08"),
        ("Бустинг и mmBERT", baseline_predictions["base_hgb"][:, 0], "#6775ae"),
        ("Ансамбль", prediction_scores, "#006c59"),
    ]:
        prediction_table, recall_values, unused_item = precision_recall_curve(
            input_data.label, model_scores
        )
        false_positive_rates, true_positive_rates, unused_item = roc_curve(
            input_data.label, model_scores
        )
        plot_axes[0, 0].plot(recall_values, prediction_table, label=model_name, c=line_color)
        plot_axes[0, 1].plot(100 * false_positive_rates, true_positive_rates, c=line_color)
    plot_axes[0, 0].legend(frameon=False, fontsize=9)
    plot_axes[0, 0].set(title="Public · отложенные сайты", xlabel="Полнота", ylabel="Точность")
    plot_axes[0, 1].set(
        title="ROC при низком FPR", xlabel="Ложные срабатывания, %", ylabel="Полнота", xlim=(0, 3)
    )
    plot_axes[0, 1].axvline(1, color="gray", linestyle="--", linewidth=0.8)
    for class_id, line_color in [(0, "#6775ae"), (1, "#006c59")]:
        plot_axes[1, 0].hist(
            prediction_scores[input_data.label == class_id],
            bins=35,
            density=True,
            color=line_color,
            alpha=0.72,
            label=["Человек", "LLM"][class_id],
        )
    plot_axes[1, 0].axvline(1, color="black", linestyle="--")
    plot_axes[1, 0].legend(frameon=False)
    plot_axes[1, 0].set(title="Строгий режим · порог 1", xlabel="Оценка", ylabel="Плотность")
    validation_table = pd.read_csv(results_dir / "adaptation.csv")
    for data_source in ["news", "public", "detect", "web"]:
        subset_rows = validation_table[
            (validation_table.name == "E5strong") & (validation_table.source == data_source)
        ]
        plot_axes[1, 1].plot(subset_rows.step, subset_rows.ap, ".-", label=data_source)
    plot_axes[1, 1].legend(ncol=2, frameon=False)
    plot_axes[1, 1].set(
        title="Дообучение mmBERT-small", xlabel="Шаг", ylabel="AP на диагностической выборке"
    )
    for current_axis in plot_axes.flat:
        current_axis.grid(alpha=0.18)
    chart_figure.savefig(results_dir / "quality.png", dpi=145)
    chart_figure, plot_axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    crawl_rows = pd.read_csv("cc_share.csv").query("domain=='ALL'")
    for language_code, line_color in [("ru", "#6775ae"), ("en", "#006c59")]:
        language_frame = crawl_rows[crawl_rows.lang == language_code]
        plot_axes[0].plot(
            language_frame.year,
            language_frame.raw_share * 100,
            "o-",
            label=language_code.upper(),
            c=line_color,
        )
    plot_axes[0].set(
        title="FineWeb и FineWeb2 · доля срабатываний",
        ylabel="Отмечено страниц, %",
        xlabel="Год обхода",
    )
    plot_axes[0].legend(frameon=False)
    results_table = pd.read_csv(results_dir / "final.csv").query(
        "mode=='strict' and source in ['news','essay','scientific_texts'] and slice=='kind'"
    )
    prediction_table = results_table.pivot(index="source", columns="key", values="recall").reindex(
        ["news", "essay", "scientific_texts"]
    )
    prediction_table.index = ["Новости", "Эссе", "Научные тексты"]
    prediction_table = prediction_table[["generated", "DP", "LP"]]
    prediction_table.columns = ["Генерация", "Глубокая правка", "Лёгкая правка"]
    prediction_table.plot.bar(ax=plot_axes[1], rot=0, color=["#006c59", "#6775ae", "#bb822e"])
    plot_axes[1].set(
        title="Ru-hard · полнота при строгом пороге", xlabel="", ylabel="Полнота", ylim=(0, 1.3)
    )
    plot_axes[1].set_yticks(np.linspace(0, 1, 6))
    plot_axes[1].legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    chart_figure.savefig(results_dir / "transfer.png", dpi=145)
    if (results_dir / "delivery.csv").is_file():
        deployment()


def deployment():
    delivery_frame = pd.read_csv(results_dir / "delivery.csv")
    field_names = {
        "archive": "Архив",
        "news": "Новости",
        "essay": "Эссе",
        "scientific_texts": "Научные тексты",
        "own": "Свои пары",
        "detect": "DetectRL-X",
        "trace": "LLMTrace",
        "published": "Новые публикации",
    }
    chart_figure, plot_axes = plt.subplots(1, 2, layout="constrained", figsize=(11, 4.1))
    for plot_axis, metric_name, chart_title, sample_pool in [
        (plot_axes[0], "recall", "Найдено машинных текстов, %", "published"),
        (plot_axes[1], "fpr", "Отмечено человеческих текстов, %", "archive"),
    ]:
        lookup_keys = [sample_pool, *list(field_names)[1:-1]]
        source_summary = (
            delivery_frame.pivot(index="source", columns="model", values=metric_name).loc[lookup_keys]
            * 100
        )
        baseline_results = delivery_frame[delivery_frame.model == "control"].set_index("source")
        item_count = (
            (baseline_results.tp + baseline_results.fn)
            if metric_name == "recall"
            else (baseline_results.fp + baseline_results.tn)
        )
        coordinates = np.arange(len(source_summary))
        for bar_offset, prediction_model, class_label, plot_color in [
            (-0.16, "control", "Контроль", "#6775ae"),
            (0.16, "ensemble", "Ансамбль", "#006c59"),
        ]:
            plot_axis.barh(
                coordinates + bar_offset,
                source_summary[prediction_model],
                height=0.31,
                label=class_label,
                color=plot_color,
            )
        plot_axis.set_yticks(
            coordinates,
            [f"{field_names[field_name]} ({item_count[field_name]})" for field_name in lookup_keys],
            fontsize=9,
        )
        plot_axis.set_title(chart_title, fontsize=11)
        plot_axis.invert_yaxis()
        plot_axis.set_axisbelow(True)
        plot_axis.grid(axis="x", alpha=0.2)
        plot_axis.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, fontsize=9
        )
    chart_figure.savefig(results_dir / "delivery.png", dpi=145)


if __name__ == "__main__":
    main()
