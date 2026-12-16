import csv
import unittest

import numpy as np

from detector.data import granite_model, processed_dir, read, sha
from detector.runtime import Detector
from detector.web import extract, strip_disclosures
from scripts.assemble import audit


class Study(unittest.TestCase):
    def test_extraction(test_case):
        page_record = (
            "<article><p>Первый.</p><script>noise()</script><p>Второй.</p><nav>link</nav></article>"
        )
        test_case.assertEqual(extract(page_record), "Первый.\nВторой.")
        test_case.assertEqual(strip_disclosures("Written by ChatGPT. Test."), "Test.")

    @unittest.skipUnless(
        (processed_dir / "pairs.jsonl").exists(), "Нужна локальная исследовательская выборка"
    )
    def test_data_and_replay(test_case):
        document_rows = list(read(processed_dir / "pairs.jsonl")) + list(
            read(processed_dir / "web.jsonl")
        )
        audit(document_rows)
        test_case.assertTrue(
            all(
                sha(document_record["text"]) == document_record["text_hash"]
                for document_record in document_rows
            )
        )
        test_case.assertTrue(
            all(
                document_record["split"] == "test"
                for document_record in document_rows
                if document_record["generator"] == granite_model
            )
        )
        test_case.assertTrue(
            all(
                document_record["crawl_date"] < "2020"
                for document_record in document_rows
                if document_record["source"] == "c4"
            )
        )
        documents_by_id = {document_record["id"]: document_record for document_record in document_rows}
        test_case.assertEqual(len(document_rows), len(documents_by_id))
        detector_model = Detector()
        with open("results/test_predictions.csv") as input_stream:
            source_record = [
                document_record
                for document_record in csv.DictReader(input_stream)
                if document_record["model"] == detector_model.model_name
                and document_record["split"] in ("test", "web_test")
            ]
        actual_scores = detector_model.predict(
            [documents_by_id[sample_record["id"]]["text"] for sample_record in source_record]
        )
        np.testing.assert_allclose(
            actual_scores,
            [float(sample_record["score"]) for sample_record in source_record],
            atol=1e-10,
        )
        test_case.assertEqual(
            (actual_scores >= detector_model.threshold).astype(int).tolist(),
            [int(sample_record["pred"]) for sample_record in source_record],
        )


if __name__ == "__main__":
    unittest.main()
