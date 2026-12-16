import csv
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from detector.data import processed_dir, read, sha
from detector.torch_model import TorchDetector, digest, results_dir, segments
from predict import predict


class WindowTests(unittest.TestCase):
    def test_positions(test_case):
        for input_size in (0, 1, 7, 190, 191, 383, 570, 571, 650000):
            for max_count in [1, 2, 3]:
                token_span = segments(input_size, 190, max_count)
                test_case.assertTrue(1 <= len(token_span) <= max_count)
                test_case.assertTrue(
                    all(
                        0 <= text_slice.start <= text_slice.stop <= input_size
                        and text_slice.stop - text_slice.start <= 190
                        for text_slice in token_span
                    )
                )
                test_case.assertTrue(
                    all(
                        previous_slice.stop <= next_slice.start
                        for previous_slice, next_slice in zip(token_span, token_span[1:])
                    )
                )
                test_case.assertEqual(token_span[0].start, 0)
                if max_count > 1:
                    test_case.assertEqual(token_span[-1].stop, input_size)
                test_case.assertEqual(
                    sum(text_slice.stop - text_slice.start for text_slice in token_span),
                    min(input_size, max_count * 190),
                )


@unittest.skipUnless(
    (results_dir / "selected.json").exists(), "Нужна сохранённая модель из эксперимента на GPU"
)
class OfflineTorch(unittest.TestCase):
    @classmethod
    def setUpClass(test_class):
        test_class.compute_device = "cuda" if torch.cuda.is_available() else "cpu"
        with (
            patch.object(socket, "getaddrinfo", side_effect=AssertionError),
            patch.object(socket.socket, "connect", side_effect=AssertionError),
        ):
            test_class.prediction_model = TorchDetector(test_class.compute_device)

    def test_deployment(test_case):
        detector_model = test_case.prediction_model
        test_case.assertEqual(
            next(detector_model.prediction_model.parameters()).device.type, test_case.compute_device
        )
        test_case.assertFalse(detector_model.prediction_model.training)
        test_case.assertEqual(detector_model.prediction_model.body.config._attn_implementation, "sdpa")
        if test_case.compute_device == "cuda":
            test_case.assertGreater(torch.cuda.max_memory_allocated(), 0)

    def test_unicode_bounds_offline(test_case):
        examples = [
            "",
            "\n",
            "a",
            "🍏",
            "漢字",
            "й",
            "и\u0306",
            "<|im_start|>",
            "Hello. " * 1200,
            ("длинная строка 🚲! " * 50000)[:650000],
        ]
        with (
            patch.object(socket, "getaddrinfo", side_effect=AssertionError),
            patch.object(socket.socket, "connect", side_effect=AssertionError),
        ):
            detector_model = test_case.prediction_model
            test_case.assertEqual(detector_model.predict([]).size, 0)
            documents = detector_model.prediction_model.tokenize(examples)
            test_case.assertEqual(documents[5], documents[6])
            test_case.assertTrue(
                all(
                    1 <= len(document) <= detector_model.model_config["recipe"]["windows"]
                    and all(len(window_tokens) <= 192 for window_tokens in document)
                    for document in documents
                )
            )
            first_scores = detector_model.predict(examples)
            second_scores = detector_model.predict(examples)
            test_case.assertTrue(np.isfinite(first_scores).all())
            np.testing.assert_array_equal(first_scores[:2], [0.0, 0.0])
            test_case.assertLess(first_scores[0], detector_model.threshold)
            np.testing.assert_allclose(first_scores, second_scores, rtol=0, atol=0.001)
            np.testing.assert_array_equal(
                first_scores >= detector_model.threshold, second_scores >= detector_model.threshold
            )

    def test_input_only(test_case):
        with tempfile.TemporaryDirectory() as temporary_dir:
            input_path, output_path = Path(temporary_dir) / "test", Path(temporary_dir) / "out"
            document_rows = [
                dict(
                    id=f'"тест,{row_index}',
                    text="Длинная дорога домой.",
                    url=str(row_index),
                    label=row_index % 2,
                    generator=str(row_index),
                )
                for row_index in range(35)
            ]
            input_path.write_text(
                "".join(json.dumps(document_record) + "\n" for document_record in document_rows)
            )
            predict(input_path, output_path, test_case.prediction_model)
            with output_path.open() as input_stream:
                input_data = list(csv.DictReader(input_stream))
            test_case.assertEqual(
                [document_record["id"] for document_record in document_rows],
                [document_record["id"] for document_record in input_data],
            )
            test_case.assertEqual(len({document_record["pred"] for document_record in input_data}), 1)
            test_case.assertLessEqual(
                np.ptp([float(document_record["score"]) for document_record in input_data]), 1e-3
            )
            original = output_path.read_bytes()
            input_path.write_text(input_path.read_text() * 2)
            with test_case.assertRaises(ValueError):
                predict(input_path, output_path, test_case.prediction_model)
            test_case.assertEqual(original, output_path.read_bytes())

    def test_integrity(test_case):
        with tempfile.TemporaryDirectory() as temporary_dir:
            file_path = Path(temporary_dir) / "bad.json"
            confidence_level = dict(test_case.prediction_model.model_config)
            confidence_level["files"] = {next(iter(confidence_level["files"])): "0" * 64}
            file_path.write_text(json.dumps(confidence_level))
            with test_case.assertRaisesRegex(ValueError, "Контрольная сумма не совпадает"):
                TorchDetector("cpu", config_path=file_path)

    @unittest.skipUnless((processed_dir / "ru_pairs.jsonl").exists(), "Нужны локальные выборки")
    def test_freeze_and_groups(test_case):
        for file_path, expected_hash in test_case.prediction_model.model_config["datasets"].items():
            test_case.assertEqual(digest(file_path), expected_hash)
        seen_ids = {}
        for model_name in ["pairs", "gpu_pairs", "ru_pairs", "web", "fresh_web", "beemo"]:
            for document_record in read(processed_dir / (model_name + ".jsonl")):
                test_case.assertEqual(sha(document_record["text"]), document_record["text_hash"])
                for lookup_key in ["text_hash", "source_document_id"]:
                    test_case.assertEqual(
                        seen_ids.setdefault(
                            (lookup_key, document_record[lookup_key]), document_record["split"]
                        ),
                        document_record["split"],
                    )
                if document_record["generator"] == "Phi-4-mini-instruct":
                    test_case.assertEqual(document_record["split"], "fresh")
                if model_name in ["fresh_web", "ru_pairs"] and not document_record["label"]:
                    test_case.assertLess(document_record["crawl_date"], "2020")


if __name__ == "__main__":
    unittest.main()
