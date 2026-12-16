"""Аудит опубликованных текстов."""

import sys

from detector.web import extract, fetch, strip_disclosures
from scripts.study_data import dataset_dir, domain, pd, read, results_dir, sha

page_urls = {
    "philly": "https://phillymarketinglabs.com/blog/the-chatgpt-revolution-transforming-content-creation-as-we-know-it/",
    "streamline": "https://www.streamline.us/blog/this-blog-post-was-written-by-an-artificial-intelligence-bet-you-cant-tell-the-difference/",
    "webdev": "https://webdev.ink/2023/06/01/LLMs-Enhancing/",
    "author": "https://webdev.ink/2023/05/27/Poverty-of-Attention/",
    "calgary": "https://365calgary.com/ai-can-make-you-smarter-or-more-delusional/",
    "music": "https://humberstone.org/2023/09/06/exploring-the-harmonious-blend-of-mindfulness-and-music-technology-in-education/",
    "blender": "https://www.blendermedia.com/resources/blog/unleash-the-power-of-chatgpt",
}


def download():
    for field_name, page_url in page_urls.items():
        try:
            document_text = extract(fetch(page_url))
            print(field_name, len(document_text), flush=True)
            (dataset_dir / f"site_{field_name}.txt").write_text(document_text)
        except Exception as caught_error:
            print(field_name, str(caught_error)[:150], flush=True)


if __name__ == "__main__" and "download" in sys.argv:
    download()


page_sections = {
    "philly": (3, 9),
    "streamline": (2, 7),
    "webdev": (5, 12),
    "author": (0, 31),
    "music": (3, 10),
    "calgary": (2, 65),
}


def evaluate():
    from detector.ensemble import Stack
    from scripts.study_data import Index

    # Только проверенные границы статей.
    page_records = []
    test_cases = []
    for site_name, (start_line, stop_line) in page_sections.items():
        text_lines = (dataset_dir / f"site_{site_name}.txt").read_text().splitlines()
        assert len(text_lines) >= stop_line
        if site_name != "author":
            assert "written by ChatGPT" in " ".join(text_lines[:start_line])
        else:
            assert "didn't use ChatGPT" in (dataset_dir / "site_webdev.txt").read_text()
        document_text = strip_disclosures("\n".join(text_lines[start_line:stop_line]))
        test_cases.append(document_text)
        page_records.append(
            dict(
                site=site_name,
                url=page_urls[site_name],
                proof=page_urls["webdev" if site_name == "author" else site_name],
                sha256=sha(document_text),
                label=int(site_name != "author"),
                start=start_line,
                end=stop_line,
                chars=len(document_text),
            )
        )
    blocked_ids = set(pd.read_parquet("public.parquet").url.map(domain))
    duplicate_index = Index()
    for file_path in [
        dataset_dir / "public.jsonl",
        dataset_dir / "external.jsonl",
        dataset_dir / "archive.jsonl",
        "data/processed/dataset.jsonl",
        "data/processed/detector/train.jsonl",
    ]:
        for document_record in read(file_path):
            if document_record.get("source_url") or document_record.get("url"):
                blocked_ids.add(domain(document_record.get("source_url") or document_record.get("url")))
            duplicate_index.add(document_record["text"], True)
    for page_record, article_text in zip(page_records, test_cases):
        assert domain(page_record["url"]) not in blocked_ids and not duplicate_index.add(article_text)
    classifier = Stack("cpu")
    for run_mode in ["strict", "f1", "global", "precision"]:
        classifier.decision_mode = run_mode
        for page_record, model_score in zip(page_records, classifier.predict(test_cases)):
            page_record[run_mode] = model_score
    pd.DataFrame(page_records).to_csv(results_dir / "followup.csv", index=False)
    print(pd.DataFrame(page_records)[["site", "label", "strict", "f1"]])


if __name__ == "__main__" and "evaluate" in sys.argv:
    evaluate()
