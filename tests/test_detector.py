import csv
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from detector.classic import fixed_windows, windows
from detector.metrics import metrics, thresholds
from detector.runtime import Detector
from predict import predict


class DetectorTest(unittest.TestCase):
    def test_windows(test_case):
        for input_size in (0, 1, 160, 1199, 2300, 650000):
            document_text = "a" * input_size
            fragments = windows(document_text)
            test_case.assertLessEqual(len(fragments), 3)
            test_case.assertLessEqual(max(map(len, fragments)), 1100)
            test_case.assertEqual(sum(map(len, fragments)), min(len(document_text), 3300))
            test_case.assertLessEqual(
                sum(map(len, fixed_windows(document_text))), min(len(document_text), 720)
            )

    def test_roc_ties(test_case):
        true_labels = np.array([0, 0, 1, 1])
        test_scores = np.array([1.0, 2.0, 2.0, 3.0])
        decision_threshold, lower_bound = thresholds(true_labels, test_scores)
        test_metrics = metrics(true_labels, test_scores, decision_threshold, lower_bound)
        test_case.assertAlmostEqual(test_metrics["tpr1"], 0.5)
        test_case.assertIsNone(test_metrics["tpr01"])
        test_case.assertEqual(test_metrics["fixed_fpr"], 0)
        test_case.assertEqual(test_metrics["fixed_tpr"], 0.5)
        test_case.assertNotIn("ap", metrics([1], [1.0], 0, 1))

    @unittest.skipUnless(Path("models/selected.json").is_file(), "Нужна локальная классическая модель")
    def test_offline(test_case):
        with (
            patch.object(socket, "getaddrinfo", side_effect=AssertionError),
            patch.object(socket.socket, "connect", side_effect=AssertionError),
        ):
            detector_model = Detector()
            prediction_scores = detector_model.predict(
                ["", "a", "\n", "🍏", "\0🌍", "z" * 650000, "ещё один отзыв", "漢字"]
            )
            test_case.assertTrue(np.isfinite(prediction_scores).all())
            np.testing.assert_array_equal(
                prediction_scores,
                detector_model.predict(
                    ["", "a", "\n", "🍏", "\0🌍", "z" * 650000, "ещё один отзыв", "漢字"]
                ),
            )

    @unittest.skipUnless(Path("models/gpu/detector.safetensors").exists(), "Нужны файлы модели")
    def test_cli_batch_identity(test_case):
        with tempfile.TemporaryDirectory() as temporary_dir:
            input_path, output_path = (
                Path(temporary_dir) / "sample.jsonl",
                Path(temporary_dir) / "out.csv",
            )
            document_rows = [
                dict(
                    id=str(column_index) + ",🚲",
                    text="Хороший чай.",
                    url="https://invalid.example/" + str(column_index),
                    label=column_index % 2,
                )
                for column_index in range(35)
            ]
            input_path.write_text(
                "".join(json.dumps(document_record) + "\n" for document_record in document_rows)
            )
            subprocess.run(
                [
                    sys.executable,
                    "predict.py",
                    "--device",
                    "cpu",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                check=True,
            )
            with output_path.open() as input_stream:
                csv_writer = list(csv.DictReader(input_stream))
            test_case.assertEqual(
                [output_row["id"] for output_row in csv_writer],
                [output_row["id"] for output_row in document_rows],
            )
            # Состав пакета влияет на округление.
            prediction_scores = np.asarray([float(output_row["score"]) for output_row in csv_writer])
            test_case.assertLessEqual(np.ptp(prediction_scores), 1e-3)
            test_case.assertEqual(len({output_row["pred"] for output_row in csv_writer}), 1)
            test_case.assertTrue(
                np.array_equal(
                    prediction_scores >= 1.0, [int(output_row["pred"]) for output_row in csv_writer]
                )
            )
            test_case.assertEqual(list(csv_writer[0]), ["id", "score", "pred"])

    def test_bad_input_atomic(test_case):
        with tempfile.TemporaryDirectory() as temporary_dir:
            input_path, output_path = Path(temporary_dir) / "in", Path(temporary_dir) / "out"
            output_path.write_text("untouched")
            for invalid_count in [
                "{}",
                "bad json",
                json.dumps({"id": "x", "text": None}),
                ('{"id":"x","text":""}\n' * 2),
            ]:
                input_path.write_text(invalid_count)
                with test_case.assertRaises(ValueError):
                    predict(input_path, output_path, object())
                test_case.assertEqual(output_path.read_text(), "untouched")
            input_path.write_text("")
            predict(input_path, output_path, object())
            test_case.assertEqual(output_path.read_text(), "id,score,pred\n")


if __name__ == "__main__":
    unittest.main()
