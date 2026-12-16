import csv
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from detector.ensemble import Stack, decision, ensemble_dir
from detector.fusion import cat_score, columns, counts, lex_score
from detector.study import language, style, view, window_stats
from predict import predict
from scripts.study_data import Index, dataset_dir, read, results_dir, write
from scripts.study_metrics import metrics, threshold
from scripts.study_train import token_targets


class Research(unittest.TestCase):
    def test_text_only(test_case):
        for file_suffix in ["", "\n", "   \n\t"]:
            test_case.assertEqual(view("и\u0306\u200b A" + file_suffix), "й A")
        test_case.assertEqual(language("Пример на русском языке"), "ru")
        test_case.assertLessEqual(len(view("а" * 650000)), 10000)
        test_case.assertLessEqual(len(view(" " * 650000)), 10000)
        test_case.assertEqual(style(["", "Два слова"]).shape, (2, 103))
        test_case.assertNotIn(42, columns("robust"))
        test_case.assertEqual(window_stats([-3.0, 2.0, 4.0])[6], 3.0)

    def test_original_offsets(test_case):
        test_case.assertEqual(
            token_targets([(0, 0), (0, 2), (2, 3), (3, 5), (5, 5)], [(0, 2), (3, 4)]),
            [-1, 1, 0, 1, -1],
        )

    def test_duplicates(test_case):
        duplicate_index = Index()
        document_text = " ".join("word" + str(row_index) for row_index in range(90))
        test_case.assertFalse(duplicate_index.add(document_text))
        test_case.assertEqual(duplicate_index.add(document_text.upper() + "\n"), "exact")
        test_case.assertEqual(duplicate_index.add(document_text + " extra words"), "near")

    def test_numeric(test_case):
        started_at = dict(
            depth=[1],
            col=np.array([[0]]),
            border=np.array([[0]]),
            leaves=np.array([[-1.0, 2.0]]),
            scale=1,
            bias=0,
        )
        np.testing.assert_array_equal(cat_score([[0], [1]], started_at), [-1.0, 2.0])
        count_matrix = counts(["", "first example"], "char")
        test_case.assertTrue(
            np.isfinite(
                lex_score(
                    count_matrix,
                    dict(
                        idf=np.ones(count_matrix.shape[1]), coef=np.ones(count_matrix.shape[1]), bias=0
                    ),
                )
            ).all()
        )
        np.testing.assert_allclose(
            decision([1, 1], ["en", "ru"], dict(ru=1.0, en=0.5), "strict"), [1.5, 1.0]
        )

    def test_tied_cutoff(test_case):
        true_labels = np.r_[np.zeros(200), np.ones(50)]
        model_scores = np.r_[np.full(200, 2), np.full(50, 4)]
        evaluation_metrics = metrics(
            true_labels, model_scores, threshold(true_labels, model_scores, "strict")
        )
        test_case.assertEqual(
            (evaluation_metrics["tp"], evaluation_metrics["fp"], evaluation_metrics["tpr1"]),
            (50, 0, 1.0),
        )

    @unittest.skipUnless((dataset_dir / "public.jsonl").exists(), "Нужны подготовленные тексты public")
    def test_public_duplicate_scan(test_case):
        lookup_index = Index()
        for document in read(dataset_dir / "public.jsonl"):
            test_case.assertFalse(lookup_index.add(document["text"]), document["id"])

    @unittest.skipUnless((results_dir / "prompt_folds.csv").exists(), "Нужен реестр промптов")
    def test_prompt_isolation(test_case):
        prompt_folds = pd.read_csv(results_dir / "prompt_folds.csv")
        test_case.assertTrue(prompt_folds.id.is_unique)
        test_case.assertEqual(set(prompt_folds.prompt_id), {0, 1, 2, 3})
        test_case.assertTrue(prompt_folds.groupby("group").prompt_id.nunique().eq(1).all())
        test_case.assertTrue(prompt_folds.groupby("group").label.nunique().eq(2).all())
        archive_rows = pd.read_csv(results_dir / "groups.csv")
        holdout_rows = archive_rows[archive_rows.part.isin(["locked", "cal"])]
        test_case.assertFalse(set(prompt_folds.group).intersection(holdout_rows.group))

    @unittest.skipUnless((results_dir / "folds.csv").exists(), "Нужны разбиения по группам")
    def test_splits(test_case):
        public_folds = pd.read_csv(results_dir / "folds.csv")
        test_case.assertTrue(public_folds.id.is_unique)
        test_case.assertEqual(public_folds.groupby("site").nunique().drop(columns="id").values.max(), 1)
        for random_seed_value in [2721, 9517]:
            for row_index in range(3):
                inner_assignments = public_folds[f"inner{random_seed_value}_{row_index}"]
                test_case.assertEqual(set(inner_assignments), {-2, -1, 0, 1, 2})
                np.testing.assert_array_equal(
                    inner_assignments == -1, public_folds[f"outer{random_seed_value}"] == row_index
                )
        external_folds = pd.read_csv(results_dir / "external_folds.csv")
        test_case.assertTrue(external_folds.id.is_unique)
        test_case.assertEqual(external_folds.groupby("group").part.nunique().max(), 1)
        test_case.assertFalse(
            (
                (external_folds.source == "detect")
                & (external_folds.family == "gemini")
                & (external_folds.part != "locked")
            ).any()
        )

    @unittest.skipUnless((ensemble_dir / "trees.npz").exists(), "Нужны локальные веса ансамбля")
    def test_offline_cli(test_case):
        with (
            patch.object(socket, "getaddrinfo", side_effect=AssertionError),
            patch.object(socket.socket, "connect", side_effect=AssertionError),
            tempfile.TemporaryDirectory() as temporary_dir,
        ):
            prediction_model = Stack("cpu")
            input_path, output_path = Path(temporary_dir) / "in", Path(temporary_dir) / "out"
            document_rows = [
                dict(id=str(item_index), text=text_item, url="https://invalid/", label=item_index % 2)
                for item_index, text_item in enumerate(
                    ["", "Пример текста.", "Пример текста.\n", "你好", "abc абв" * 92857 + "x"]
                )
            ]
            write(input_path, document_rows)
            predict(input_path, output_path, prediction_model)
            initial_value = output_path.read_bytes()
            with output_path.open() as input_stream:
                actual_value = list(csv.DictReader(input_stream))
            test_case.assertEqual(
                [sample_record["id"] for sample_record in actual_value],
                [sample_record["id"] for sample_record in document_rows],
            )
            test_case.assertEqual(actual_value[0]["pred"], "0")
            test_case.assertEqual(actual_value[1]["score"], actual_value[2]["score"])
            predict(input_path, output_path, prediction_model)
            test_case.assertEqual(initial_value, output_path.read_bytes())
            write(input_path, document_rows + [document_rows[0]])
            with test_case.assertRaises(ValueError):
                predict(input_path, output_path, prediction_model)
            test_case.assertEqual(initial_value, output_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
