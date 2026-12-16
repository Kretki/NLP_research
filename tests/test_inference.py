import csv
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from detector.data import read, sha, write
from detector.inference import WebDetector, adjust, config_path, script_group
from predict import predict
from scripts.calibration import calibrate, cutoff
from scripts.corpus import dataset_dir


class CalibrationTests(unittest.TestCase):
    def test_complete_ties(test_case):
        true_labels = [1, 0, 1, 0]
        test_case.assertGreater(cutoff(true_labels, [1.0, 1.0, 1.0, 1.0], 0.035), 1)
        test_case.assertEqual(cutoff(true_labels, [4.0, 3.0, 3.0, 1.0], 0.035), 3.5)
        with test_case.assertRaises(ValueError):
            cutoff([0, 0], [1.0, 0.0], 0.01)
        with test_case.assertRaises(ValueError):
            cutoff([1, 0], [np.nan, 1.0], 0.01)

    def test_text_only(test_case):
        test_case.assertEqual(script_group("Ёж. Кофе. 123"), "ru")
        test_case.assertEqual(script_group("漢字🌏"), "default")
        test_case.assertEqual(script_group("яяяxx"), "default")
        test_case.assertEqual(script_group("x" * 2400 + "я" * 645200 + "x" * 2400), "default")
        model_config = {"ru": {"cut": -2, "scale": 0.5}, "default": {"cut": 2, "scale": 1}}
        np.testing.assert_array_equal(
            adjust(["ру", "en", " ", "EN"], [-2, 1, 100, 2], model_config), [1, 0, 0, 1]
        )
        with test_case.assertRaises(ValueError):
            adjust(["text"], [], model_config)

    def test_reject_holdout(test_case):
        with test_case.assertRaises(AssertionError):
            calibrate([dict(split="test")], np.zeros(1))


@unittest.skipUnless((dataset_dir / "final.jsonl").exists(), "Нужны подготовленные локальные данные")
class DataTests(unittest.TestCase):
    def test_domains_families_hashes(test_case):
        site_domains = {}
        source_groups = {}
        for document_record in read(dataset_dir / "final.jsonl"):
            test_case.assertEqual(sha(document_record["text"]), document_record["text_hash"])
            test_case.assertEqual(
                site_domains.setdefault(
                    document_record["domain"], document_record["source_document_id"]
                ),
                document_record["source_document_id"],
            )
            test_case.assertEqual(
                source_groups.setdefault(
                    document_record["source_document_id"], document_record["split"]
                ),
                document_record["split"],
            )
            if document_record["label"]:
                test_case.assertEqual(
                    document_record["generator_family"] == "Phi", document_record["split"] == "test"
                )
            else:
                test_case.assertLess(document_record["crawl_date"], "2020")
        for document_record in read(dataset_dir / "web.jsonl"):
            if document_record["label"]:
                test_case.assertNotIn(document_record["domain"], site_domains)
                test_case.assertNotIn(document_record["evidence"], document_record["text"])
            else:
                test_case.assertEqual(source_groups[document_record["id"]], "test_human")

    def test_calibration_only(test_case):
        from scripts.train import data, training_log

        unused_item, unused_item, calibration_rows = data()
        if not config_path.exists():
            test_case.skipTest("Модель ещё не зафиксирована")
        model_config = json.loads(config_path.read_text())
        with np.load(training_log / (model_config["trial"] + ".npz")) as training_archive:
            model_specs, low_threshold, statistics = calibrate(
                calibration_rows, training_archive["calibration"]
            )
        test_case.assertEqual(model_specs, model_config["calibration"])
        test_case.assertEqual(low_threshold, model_config["low_threshold"])
        test_case.assertTrue(
            all(
                classifier["fpr"] <= 0.035 and classifier["fixed_fpr"] <= 0.01
                for classifier in statistics.values()
            )
        )


@unittest.skipUnless(
    Path("models/gpu/detector.safetensors").exists(), "Нужны веса контрольного детектора"
)
class InferenceTests(unittest.TestCase):
    def test_offline_device_and_csv(test_case):
        compute_device = "cuda" if torch.cuda.is_available() else "cpu"
        with (
            patch.object(socket.socket, "connect", side_effect=AssertionError),
            patch.object(socket, "getaddrinfo", side_effect=AssertionError),
            tempfile.TemporaryDirectory() as temporary_dir,
        ):
            prediction_model = WebDetector(compute_device)
            test_case.assertEqual(
                next(prediction_model.prediction_model.parameters()).device.type, compute_device
            )
            source_name, destination = Path(temporary_dir) / "in", Path(temporary_dir) / "out"
            document_rows = [
                dict(id=str(row_index), text=text_item)
                for row_index, text_item in enumerate(
                    ["", "   ", "🧠", "Ё", "е\u0308", "Небо!" * 130000]
                )
            ]
            document_rows.append(dict(id='",🚲', text="Ё", lang="en", source_url="ignored"))
            write(source_name, document_rows)
            predict(source_name, destination, prediction_model)
            initial_value = destination.read_bytes()
            with destination.open() as broken_path:
                actual_value = list(csv.DictReader(broken_path))
            test_case.assertEqual(
                [sample_record["id"] for sample_record in actual_value],
                [document_record["id"] for document_record in document_rows],
            )
            test_case.assertEqual(actual_value[3]["score"], actual_value[-1]["score"])
            test_case.assertEqual(
                [float(document_record["score"]) for document_record in actual_value[:2]], [0.0, 0.0]
            )
            test_case.assertTrue(
                all(
                    np.isfinite(float(document_record["score"]))
                    and (float(document_record["score"]) >= 1) == bool(int(document_record["pred"]))
                    for document_record in actual_value
                )
            )
            predict(source_name, destination, prediction_model)
            test_case.assertEqual(initial_value, destination.read_bytes())
            write(source_name, document_rows + [document_rows[0]])
            with test_case.assertRaises(ValueError):
                predict(source_name, destination, prediction_model)
            test_case.assertEqual(initial_value, destination.read_bytes())

    def test_weight_check(test_case):
        model_config = json.loads(config_path.read_text())
        with tempfile.TemporaryDirectory() as temporary_dir:
            broken_path = Path(temporary_dir) / "broken.json"
            model_config["files"][next(iter(model_config["files"]))] = "0" * 64
            broken_path.write_text(json.dumps(model_config))
            with test_case.assertRaisesRegex(ValueError, "Контрольная сумма не совпадает"):
                WebDetector("cpu", broken_path)
