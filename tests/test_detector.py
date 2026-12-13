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
    def test_windows(self):
        for size in (0, 1, 160, 1199, 2300, 650000):
            s = "a" * size
            fragments = windows(s)
            self.assertLessEqual(len(fragments), 3)
            self.assertLessEqual(max(map(len, fragments)), 1100)
            self.assertEqual(sum(map(len, fragments)), min(len(s), 3300))
            self.assertLessEqual(sum(map(len, fixed_windows(s))), min(len(s), 720))

    def test_roc_ties(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([1.0, 2.0, 2.0, 3.0])
        th, lo = thresholds(y, s)
        a = metrics(y, s, th, lo)
        self.assertAlmostEqual(a["tpr1"], 0.5)
        self.assertIsNone(a["tpr01"])
        self.assertEqual(a["fixed_fpr"], 0)
        self.assertEqual(a["fixed_tpr"], 0.5)
        self.assertNotIn("ap", metrics([1], [1.0], 0, 1))

    @unittest.skipUnless(Path("models/selected.json").is_file(), "local classical model")
    def test_offline(self):
        with (
            patch.object(socket, "getaddrinfo", side_effect=AssertionError),
            patch.object(socket.socket, "connect", side_effect=AssertionError),
        ):
            d = Detector()
            scores = d.predict(["", "a", "\n", "🍏", "\0🌍", "z" * 650000, "ещё один отзыв", "漢字"])
            self.assertTrue(np.isfinite(scores).all())
            np.testing.assert_array_equal(
                scores, d.predict(["", "a", "\n", "🍏", "\0🌍", "z" * 650000, "ещё один отзыв", "漢字"])
            )

    @unittest.skipUnless(Path("models/gpu/detector.safetensors").exists(), "requires model files")
    def test_cli_batch_identity(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "sample.jsonl", Path(td) / "out.csv"
            rows = [
                dict(
                    id=str(j) + ",🚲",
                    text="Хороший чай.",
                    url="https://invalid.example/" + str(j),
                    label=j % 2,
                )
                for j in range(35)
            ]
            a.write_text("".join(json.dumps(r) + "\n" for r in rows))
            subprocess.run(
                [
                    sys.executable,
                    "predict.py",
                    "--device",
                    "cpu",
                    "--input",
                    str(a),
                    "--output",
                    str(b),
                ],
                check=True,
            )
            with b.open() as f:
                out = list(csv.DictReader(f))
            self.assertEqual([x["id"] for x in out], [x["id"] for x in rows])
            # Different final batch sizes can change the last bits of CPU matrix products.
            scores = np.asarray([float(x["score"]) for x in out])
            self.assertLessEqual(np.ptp(scores), 1e-3)
            self.assertEqual(len({x["pred"] for x in out}), 1)
            self.assertTrue(np.array_equal(scores >= 1.0, [int(x["pred"]) for x in out]))
            self.assertEqual(list(out[0]), ["id", "score", "pred"])

    def test_bad_input_atomic(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "in", Path(td) / "out"
            b.write_text("untouched")
            for invalid in [
                "{}",
                "bad json",
                json.dumps({"id": "x", "text": None}),
                ('{"id":"x","text":""}\n' * 2),
            ]:
                a.write_text(invalid)
                with self.assertRaises(ValueError):
                    predict(a, b, object())
                self.assertEqual(b.read_text(), "untouched")
            a.write_text("")
            predict(a, b, object())
            self.assertEqual(b.read_text(), "id,score,pred\n")


if __name__ == "__main__":
    unittest.main()
