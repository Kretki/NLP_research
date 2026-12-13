import csv
import unittest

import numpy as np

from detector.data import IBM, PROC, read, sha
from detector.runtime import Detector
from detector.web import extract, strip_disclosures
from scripts.assemble import audit


class Study(unittest.TestCase):
    def test_extraction(self):
        page = "<article><p>Первый.</p><script>noise()</script><p>Второй.</p><nav>link</nav></article>"
        self.assertEqual(extract(page), "Первый.\nВторой.")
        self.assertEqual(strip_disclosures("Written by ChatGPT. Test."), "Test.")

    @unittest.skipUnless((PROC / "pairs.jsonl").exists(), "local study dataset required")
    def test_data_and_replay(self):
        rows = list(read(PROC / "pairs.jsonl")) + list(read(PROC / "web.jsonl"))
        audit(rows)
        self.assertTrue(all(sha(r["text"]) == r["text_hash"] for r in rows))
        self.assertTrue(all(r["split"] == "test" for r in rows if r["generator"] == IBM))
        self.assertTrue(all(r["crawl_date"] < "2020" for r in rows if r["source"] == "c4"))
        ids = {r["id"]: r for r in rows}
        self.assertEqual(len(rows), len(ids))
        d = Detector()
        with open("results/test_predictions.csv") as f:
            rec = [
                r
                for r in csv.DictReader(f)
                if r["model"] == d.name and r["split"] in ("test", "web_test")
            ]
        s = d.predict([ids[x["id"]]["text"] for x in rec])
        np.testing.assert_allclose(s, [float(x["score"]) for x in rec], atol=1e-10)
        self.assertEqual((s >= d.threshold).astype(int).tolist(), [int(x["pred"]) for x in rec])


if __name__ == "__main__":
    unittest.main()
