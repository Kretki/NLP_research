import csv
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from detector.data import PROC, read, sha
from detector.torch_model import OUT, TorchDetector, digest, segments
from predict import predict


class WindowTests(unittest.TestCase):
    def test_positions(self):
        for size in (0, 1, 7, 190, 191, 383, 570, 571, 650000):
            for limit in [1, 2, 3]:
                span = segments(size, 190, limit)
                self.assertTrue(1 <= len(span) <= limit)
                self.assertTrue(
                    all(0 <= s.start <= s.stop <= size and s.stop - s.start <= 190 for s in span)
                )
                self.assertTrue(all(a.stop <= b.start for a, b in zip(span, span[1:])))
                self.assertEqual(span[0].start, 0)
                if limit > 1:
                    self.assertEqual(span[-1].stop, size)
                self.assertEqual(sum(s.stop - s.start for s in span), min(size, limit * 190))


@unittest.skipUnless((OUT / "selected.json").exists(), "requires frozen GPU trial")
class OfflineTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        with (
            patch.object(socket, "getaddrinfo", side_effect=AssertionError),
            patch.object(socket.socket, "connect", side_effect=AssertionError),
        ):
            cls.model = TorchDetector(cls.device)

    def test_deployment(self):
        d = self.model
        self.assertEqual(next(d.model.parameters()).device.type, self.device)
        self.assertFalse(d.model.training)
        self.assertEqual(d.model.body.config._attn_implementation, "sdpa")
        if self.device == "cuda":
            self.assertGreater(torch.cuda.max_memory_allocated(), 0)

    def test_unicode_bounds_offline(self):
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
            d = self.model
            self.assertEqual(d.predict([]).size, 0)
            docs = d.model.tokenize(examples)
            self.assertEqual(docs[5], docs[6])
            self.assertTrue(
                all(
                    1 <= len(doc) <= d.cfg["recipe"]["windows"] and all(len(w) <= 192 for w in doc)
                    for doc in docs
                )
            )
            a = d.predict(examples)
            b = d.predict(examples)
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a[:2], [0.0, 0.0])
            self.assertLess(a[0], d.threshold)
            np.testing.assert_allclose(a, b, rtol=0, atol=0.001)
            np.testing.assert_array_equal(a >= d.threshold, b >= d.threshold)

    def test_input_only(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "test", Path(td) / "out"
            rows = [
                dict(
                    id=f'"тест,{i}',
                    text="Длинная дорога домой.",
                    url=str(i),
                    label=i % 2,
                    generator=str(i),
                )
                for i in range(35)
            ]
            a.write_text("".join(json.dumps(r) + "\n" for r in rows))
            predict(a, b, self.model)
            with b.open() as f:
                data = list(csv.DictReader(f))
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in data])
            self.assertEqual(len({r["pred"] for r in data}), 1)
            self.assertLessEqual(np.ptp([float(r["score"]) for r in data]), 1e-3)
            original = b.read_bytes()
            a.write_text(a.read_text() * 2)
            with self.assertRaises(ValueError):
                predict(a, b, self.model)
            self.assertEqual(original, b.read_bytes())

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.json"
            conf = dict(self.model.cfg)
            conf["files"] = {next(iter(conf["files"])): "0" * 64}
            path.write_text(json.dumps(conf))
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                TorchDetector("cpu", config=path)

    @unittest.skipUnless((PROC / "ru_pairs.jsonl").exists(), "requires local datasets")
    def test_freeze_and_groups(self):
        for file, h in self.model.cfg["datasets"].items():
            self.assertEqual(digest(file), h)
        seen = {}
        for name in ["pairs", "gpu_pairs", "ru_pairs", "web", "fresh_web", "beemo"]:
            for r in read(PROC / (name + ".jsonl")):
                self.assertEqual(sha(r["text"]), r["text_hash"])
                for key in ["text_hash", "source_document_id"]:
                    self.assertEqual(seen.setdefault((key, r[key]), r["split"]), r["split"])
                if r["generator"] == "Phi-4-mini-instruct":
                    self.assertEqual(r["split"], "fresh")
                if name in ["fresh_web", "ru_pairs"] and not r["label"]:
                    self.assertLess(r["crawl_date"], "2020")


if __name__ == "__main__":
    unittest.main()
