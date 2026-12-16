"""Сверка массивов и таблиц после повторного расчёта."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.study_data import dataset_dir, digest, results_dir
from scripts.study_features import load


def compare(root_dir):
    statistics = {}

    def check(feature_name, reference_array, replayed_array):
        if reference_array.shape != replayed_array.shape or not np.isfinite(replayed_array).all():
            raise ValueError(
                f"В массиве {feature_name} изменилась форма или появились недопустимые значения."
            )
        difference = np.abs(reference_array.astype(float) - replayed_array)
        statistics[feature_name] = dict(
            values=reference_array.size,
            different=int(np.count_nonzero(difference)),
            max_abs_delta=float(difference.max()),
        )

    for data_source in ["public", "tune", "archive", "locked", "practical"]:
        for branch_name in [
            "control",
            "partial",
            "rank",
            "frida",
            "ruai",
            "voi",
            "style",
            "E5strong",
            "E5",
            "E5full",
        ]:
            file_path = (
                root_dir / "first_features" / f"{data_source}-canonical-{branch_name}-float32-192.npz"
            )
            if file_path.exists():
                with np.load(file_path) as saved_archive:
                    original_features = saved_archive["x"]
            else:
                original_features = np.load(
                    root_dir / "first_features" / f"{data_source}-{branch_name}.npy"
                )
            check(f"{data_source}/{branch_name}", original_features, load(data_source, branch_name))

    for file_path in sorted((root_dir / "first_lex").glob("*.npz")):
        with (
            np.load(file_path) as reference_archive,
            np.load(dataset_dir / "lex" / file_path.name) as current_archive,
        ):
            if "coef" not in reference_archive:
                continue
            for lookup_key in ["score", "idf", "coef", "bias"]:
                check(
                    f"{file_path.stem}/{lookup_key}",
                    reference_archive[lookup_key],
                    current_archive[lookup_key],
                )

    text_hashes = {}
    for original, replay_path in [
        ("first_oof.csv", "public_stack.csv"),
        ("first_final.csv", "final.csv"),
    ]:
        text_hashes[replay_path] = digest(results_dir / replay_path)
        if text_hashes[replay_path] != digest(root_dir / original):
            raise ValueError(f"Изменилась таблица {replay_path}")
    output_data = dict(
        arrays=len(statistics),
        values=sum(comparison_stats["values"] for comparison_stats in statistics.values()),
        changed=sum(comparison_stats["different"] for comparison_stats in statistics.values()),
        max_abs_delta=max(
            comparison_stats["max_abs_delta"] for comparison_stats in statistics.values()
        ),
        tables=text_hashes,
    )
    if len(statistics) != 114 or output_data["max_abs_delta"] > 0.001:
        raise ValueError(f"Результаты повторного расчёта различаются. {output_data}")
    print(output_data)
    (results_dir / "replay.json").write_text(
        json.dumps({**output_data, "detail": statistics}, indent=2) + "\n"
    )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--reference", type=Path, default=Path("experiments/study"))
    compare(argument_parser.parse_args().reference)
