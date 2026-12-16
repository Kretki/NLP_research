from pathlib import Path

from detector.web import extract, fetch

if __name__ == "__main__":
    for row_index, page_url in enumerate(Path("configs/holdout_urls.txt").read_text().splitlines()):
        try:
            extracted_text = extract(fetch(page_url))
            print(row_index, len(extracted_text), flush=True)
        except Exception as caught_error:
            print(row_index, type(caught_error).__name__, str(caught_error), flush=True)
