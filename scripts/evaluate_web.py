"""Загрузка страниц с записью ошибок извлечения."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import csv

from detector.data import lang, norm, sha
from detector.web import extract, fetch, strip_disclosures
from predict import load_detector


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--urls", required=True)
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    arguments = argument_parser.parse_args()
    detector_model = load_detector(arguments.device)
    with (
        open(arguments.urls, encoding="utf8") as input_stream,
        open(arguments.output, "w", encoding="utf8", newline="") as output_stream,
    ):
        csv_writer = csv.writer(output_stream)
        csv_writer.writerow("url lang chars sha256 score pred error".split())
        for input_line in input_stream:
            page_url = input_line.strip()
            if not page_url:
                continue
            try:
                extracted_text = strip_disclosures(norm(extract(fetch(page_url))))
                if not extracted_text:
                    raise ValueError("На странице не найден текст статьи.")
                prediction_score = float(detector_model.predict([extracted_text])[0])
                csv_writer.writerow(
                    [
                        page_url,
                        lang(extracted_text),
                        len(extracted_text),
                        sha(extracted_text),
                        prediction_score,
                        int(prediction_score >= detector_model.threshold),
                        "",
                    ]
                )
            except (OSError, ValueError, RuntimeError) as caught_error:
                csv_writer.writerow([page_url, "", "", "", "", "", str(caught_error)])


if __name__ == "__main__":
    main()
