"""One public request per site candidate. HTML is parsed, never executed."""

from pathlib import Path

from detector.web import extract, fetch

if __name__ == "__main__":
    for i, url in enumerate(Path("configs/holdout_urls.txt").read_text().splitlines()):
        try:
            s = extract(fetch(url))
            print(i, len(s), flush=True)
        except Exception as e:
            print(i, type(e).__name__, str(e), flush=True)
