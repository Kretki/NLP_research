"""Opt-in online extraction. Failures are retained as explicit rows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import csv

from detector.data import lang, norm, sha
from detector.web import extract, fetch, strip_disclosures
from predict import load_detector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--urls", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    det = load_detector(a.device)
    with open(a.urls, encoding="utf8") as f, open(a.output, "w", encoding="utf8", newline="") as out:
        w = csv.writer(out)
        w.writerow("url lang chars sha256 score pred error".split())
        for line in f:
            url = line.strip()
            if not url:
                continue
            try:
                s = strip_disclosures(norm(extract(fetch(url))))
                if not s:
                    raise ValueError("No article detected")
                score = float(det.predict([s])[0])
                w.writerow([url, lang(s), len(s), sha(s), score, int(score >= det.threshold), ""])
            except (OSError, ValueError, RuntimeError) as e:
                w.writerow([url, "", "", "", "", "", str(e)])


if __name__ == "__main__":
    main()
