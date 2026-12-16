"""Сверка метрик и файлов без исходных текстов."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.package import assets, manifest_path

results_dir = Path("results/study")


def digest(file_path):
    with open(file_path, "rb") as input_stream:
        return hashlib.file_digest(input_stream, "sha256").hexdigest()


def read(file_path):
    return json.loads(Path(file_path).read_text())


def check(condition, message_text):
    if not condition:
        raise ValueError(message_text)


def verify(verify_weights=False):
    model_config = read("configs/ensemble.json")
    frozen_state = read(results_dir / "frozen.json")
    check(
        digest(results_dir / "candidates.csv")
        == model_config["selection"]
        == frozen_state["selection"],
        "Изменились результаты отбора модели.",
    )
    fold_assignments = pd.read_csv(results_dir / "folds.csv")
    check(
        fold_assignments.id.is_unique
        and fold_assignments.groupby("site").nunique().drop(columns="id").max().max() == 1,
        "Сайты public попали в разные части разбиения.",
    )
    external_folds = pd.read_csv(results_dir / "external_folds.csv")
    check(
        external_folds.id.is_unique and external_folds.groupby("group").part.nunique().max() == 1,
        "Обнаружено пересечение групп внешнего корпуса.",
    )
    all_oof_rows = pd.read_csv(results_dir / "public_stack.csv").query("slice=='all'")
    summary_rows = pd.read_csv(results_dir / "summary.csv").set_index("mode")
    for run_mode, input_line in summary_rows.iterrows():
        document_rows = all_oof_rows[all_oof_rows["mode"] == run_mode]
        check(
            set(document_rows.seed) == {2721, 9517} and len(document_rows) == 2,
            "Отсутствует ожидаемое разбиение.",
        )
        np.testing.assert_allclose(document_rows[summary_rows.columns].mean(), input_line, atol=1e-10)
    for input_row in all_oof_rows.itertuples():
        check(
            input_row.n
            == len(fold_assignments)
            == input_row.tp + input_row.fp + input_row.tn + input_row.fn,
            "Неверное количество документов.",
        )
        for row_index in range(3):
            np.testing.assert_array_equal(
                fold_assignments[f"inner{input_row.seed}_{row_index}"] == -1,
                fold_assignments[f"outer{input_row.seed}"] == row_index,
            )
        if input_row.mode in ("strict", "f1"):
            official = read(results_dir / f"public_{input_row.seed}_{input_row.mode}.json")
            np.testing.assert_allclose(
                [
                    input_row.ap,
                    input_row.auc,
                    input_row.tpr1,
                    input_row.f1,
                    input_row.fpr,
                    input_row.recall,
                ],
                [
                    official[field_name]
                    for field_name in ("pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1", "fpr", "tpr")
                ],
                atol=1e-10,
            )
    delivery_results = pd.read_csv(results_dir / "delivery.csv")
    scored_rows = delivery_results[delivery_results.model == "ensemble"]
    check(
        (scored_rows.compared == scored_rows.n).all()
        and (scored_rows.flips == 0).all()
        and scored_rows.max_delta.max() <= 1e-3,
        "Прогнозы программы расходятся с контрольными значениями.",
    )
    crawl_rows = pd.read_csv("cc_share.csv")
    check(
        list(crawl_rows.columns)
        == "year lang domain n_docs raw_share corrected_share ci_low ci_high".split(),
        "Неверный состав столбцов Common Crawl.",
    )
    check(
        crawl_rows.raw_share.between(0, 1).all()
        and (crawl_rows.n_docs > 0).all()
        and (crawl_rows.ci_low <= crawl_rows.ci_high).all(),
        "Недопустимые значения в таблице Common Crawl.",
    )
    total_rows = crawl_rows[crawl_rows.domain == "ALL"].set_index(["year", "lang"])
    check(total_rows.index.is_unique, "Повторяется срез Common Crawl.")
    for data_item in read(results_dir / "cc_scenarios.json"):
        source_record = total_rows.loc[(data_item["year"], data_item["lang"])]
        false_positive_rate, true_positive_rate = (
            data_item["fp"] / data_item["n_human"],
            data_item["tp"] / data_item["n_ai"],
        )
        np.testing.assert_allclose(
            source_record.corrected_share,
            (source_record.raw_share - false_positive_rate)
            / (true_positive_rate - false_positive_rate),
            atol=1e-10,
        )
    benchmark_data = read(results_dir / "benchmark.json")
    check(
        benchmark_data["manifest"] == frozen_state["manifest"]
        and benchmark_data["changed"] == 0
        and benchmark_data["max_abs_delta"] <= 0.001,
        "Результаты замера не соответствуют контрольным.",
    )
    check(
        len(benchmark_data["runs"]) == 2
        and all(
            document_record["seconds"] < 1800
            and document_record["docs"] == 3000
            and document_record["rss_mib"] < 32768
            and document_record["reserved_vram_mib"] < 16384
            for document_record in benchmark_data["runs"]
        ),
        "Превышен лимит времени или памяти.",
    )
    check(digest(manifest_path) == frozen_state["manifest"], "Изменился реестр файлов модели.")
    metadata = read(manifest_path)
    check(
        metadata["spec"] == model_config["spec"]
        and metadata["rules"]["other"] == max(metadata["rules"]["ru"], metadata["rules"]["en"]),
        "Конфигурация модели не совпадает.",
    )
    model_files, repository_files = assets()
    if verify_weights:
        repository_files.update(model_files)
    for asset_path, current_value in repository_files.items():
        check(Path(asset_path).is_file(), "Отсутствует файл " + asset_path)
        check(digest(asset_path) == current_value, "Изменился файл " + asset_path)
    print(
        "Проверено записей public",
        len(fold_assignments),
        "• Внешних групп",
        external_folds.group.nunique(),
        "• Парных прогнозов",
        int(scored_rows.n.sum()),
        "• Срезов Common Crawl",
        len(total_rows),
        "• Веса проверены",
        "да" if verify_weights else "нет",
    )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--weights", action="store_true")
    verify(argument_parser.parse_args().weights)
