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
from detector.inference import MODEL_CONFIG, WebDetector, adjust, script_group
from predict import predict
from scripts.calibration import calibrate, cutoff
from scripts.corpus import D


class CalibrationTests(unittest.TestCase):
    def test_complete_ties(self):
        y = [1, 0, 1, 0]
        self.assertGreater(cutoff(y, [1.0, 1.0, 1.0, 1.0], 0.035), 1)
        self.assertEqual(cutoff(y, [4.0, 3.0, 3.0, 1.0], 0.035), 3.5)
        with self.assertRaises(ValueError):
            cutoff([0, 0], [1.0, 0.0], 0.01)
        with self.assertRaises(ValueError):
            cutoff([1, 0], [np.nan, 1.0], 0.01)

    def test_text_only(self):
        self.assertEqual(script_group("Ёж. Кофе. 123"), "ru")
        self.assertEqual(script_group("漢字🌏"), "default")
        self.assertEqual(script_group("яяяxx"), "default")
        self.assertEqual(script_group("x" * 2400 + "я" * 645200 + "x" * 2400), "default")
        cfg = {"ru": {"cut": -2, "scale": 0.5}, "default": {"cut": 2, "scale": 1}}
        np.testing.assert_array_equal(
            adjust(["ру", "en", " ", "EN"], [-2, 1, 100, 2], cfg), [1, 0, 0, 1]
        )
        with self.assertRaises(ValueError):
            adjust(["text"], [], cfg)

    def test_reject_holdout(self):
        with self.assertRaises(AssertionError):
            calibrate([dict(split="test")], np.zeros(1))


@unittest.skipUnless((D / "final.jsonl").exists(), "requires locally prepared data")
class DataTests(unittest.TestCase):
    def test_domains_families_hashes(self):
        domains = {}
        homes = {}
        for r in read(D / "final.jsonl"):
            self.assertEqual(sha(r["text"]), r["text_hash"])
            self.assertEqual(
                domains.setdefault(r["domain"], r["source_document_id"]), r["source_document_id"]
            )
            self.assertEqual(homes.setdefault(r["source_document_id"], r["split"]), r["split"])
            if r["label"]:
                self.assertEqual(r["generator_family"] == "Phi", r["split"] == "test")
            else:
                self.assertLess(r["crawl_date"], "2020")
        for r in read(D / "web.jsonl"):
            if r["label"]:
                self.assertNotIn(r["domain"], domains)
                self.assertNotIn(r["evidence"], r["text"])
            else:
                self.assertEqual(homes[r["id"]], "test_human")

    def test_calibration_only(self):
        from scripts.train import LOG, data

        _, _, cal = data()
        if not MODEL_CONFIG.exists():
            self.skipTest("awaiting freeze")
        cfg = json.loads(MODEL_CONFIG.read_text())
        with np.load(LOG / (cfg["trial"] + ".npz")) as f:
            specs, low, stats = calibrate(cal, f["calibration"])
        self.assertEqual(specs, cfg["calibration"])
        self.assertEqual(low, cfg["low_threshold"])
        self.assertTrue(all(m["fpr"] <= 0.035 and m["fixed_fpr"] <= 0.01 for m in stats.values()))


@unittest.skipUnless(
    Path("models/gpu/detector.safetensors").exists(), "requires frozen detector weights"
)
class InferenceTests(unittest.TestCase):
    def test_offline_device_and_csv(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with (
            patch.object(socket.socket, "connect", side_effect=AssertionError),
            patch.object(socket, "getaddrinfo", side_effect=AssertionError),
            tempfile.TemporaryDirectory() as d,
        ):
            model = WebDetector(device)
            self.assertEqual(next(model.model.parameters()).device.type, device)
            source, dest = Path(d) / "in", Path(d) / "out"
            rows = [
                dict(id=str(i), text=t)
                for i, t in enumerate(["", "   ", "🧠", "Ё", "е\u0308", "Небо!" * 130000])
            ]
            rows.append(dict(id='",🚲', text="Ё", lang="en", source_url="ignored"))
            write(source, rows)
            predict(source, dest, model)
            before = dest.read_bytes()
            with dest.open() as f:
                actual = list(csv.DictReader(f))
            self.assertEqual([x["id"] for x in actual], [r["id"] for r in rows])
            self.assertEqual(actual[3]["score"], actual[-1]["score"])
            self.assertEqual([float(r["score"]) for r in actual[:2]], [0.0, 0.0])
            self.assertTrue(
                all(
                    np.isfinite(float(r["score"])) and (float(r["score"]) >= 1) == bool(int(r["pred"]))
                    for r in actual
                )
            )
            predict(source, dest, model)
            self.assertEqual(before, dest.read_bytes())
            write(source, rows + [rows[0]])
            with self.assertRaises(ValueError):
                predict(source, dest, model)
            self.assertEqual(before, dest.read_bytes())

    def test_weight_check(self):
        cfg = json.loads(MODEL_CONFIG.read_text())
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "broken.json"
            cfg["files"][next(iter(cfg["files"]))] = "0" * 64
            f.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                WebDetector("cpu", f)
