"""Проверка на отдельных сайтах."""

import re
import subprocess

from detector.web import extract, fetch, strip_disclosures
from scripts.study_data import (
    Index,
    dataset_dir,
    digest,
    domain,
    example,
    pd,
    read,
    results_dir,
    sha,
    uid,
    write,
)

page_sources = [
    (
        "sarah",
        "https://sarahcoded.wordpress.com/2023/03/16/revolutionizing-code-production-how-ai-is-changing-the-game/",
    ),
    ("author", "https://sarahcoded.wordpress.com/latest-posts/"),
    (
        "solutions",
        "https://solutionsm.ca/en/artificial-intelligence-when-the-computer-writes-about-the-computer/",
    ),
    ("platt", "https://rebeccaplatt.substack.com/p/the-rise-of-ai-in-content-creation"),
    ("human", "https://sanguinecha.me/ai-use"),
]
source_revision = "2d6477427de88ec8ad86698917fe16f49a556b81"
hard_sources = {
    "essay": ["original_essay", "generated_essays", "paraphrased_essays"],
    "scientific_texts": ["orig_scientific", "generated_scientific", "paraphrased_scientific"],
}


def download():
    root_dir = dataset_dir / "ruhard"
    root_dir.mkdir(exist_ok=True)
    for directory_path, field_names in hard_sources.items():
        for model_name in field_names:
            page_url = f"https://raw.githubusercontent.com/CoffeBank/Ru-hard-detection-dataset/{source_revision}/main/{directory_path}/{model_name}.json"
            file_path = root_dir / (model_name + ".json")
            if not file_path.exists():
                subprocess.run(
                    ["curl", "-fsSL", "--max-time", "55", page_url, "-o", str(file_path)], check=True
                )
    for model_name, page_url in page_sources:
        try:
            extracted_text = extract(fetch(page_url))
            (dataset_dir / f"{model_name}.txt").write_text(extracted_text)
            print(model_name, len(extracted_text), flush=True)
        except Exception as caught_error:
            print(model_name, str(caught_error)[:120], flush=True)


if __name__ == "__main__":
    import sys

    if "download" in sys.argv:
        download()


def new_pages():
    from detector.data import raw_data_dir
    from detector.web import dom

    page_urls = dict(page_sources)
    document_texts = {
        page_name: (dataset_dir / f"{page_name}.txt").read_text().splitlines()
        for page_name in page_urls
    }

    def raw(field_name):
        return (raw_data_dir / (sha(page_urls[field_name]) + ".html")).read_text()

    assert "written entirely by ChatGPT" in raw("author")
    assert "written entirely by AI" in document_texts["platt"][0]
    assert "written entirely by a human" in document_texts["human"][0]
    paragraphs = [
        paragraph_node.text_content().strip()
        for paragraph_node in dom.fromstring(raw("solutions")).xpath("//p")
    ]
    assert "written entirely" in paragraphs[0] and "What do you think" in paragraphs[11]
    sampled_indices = {
        "sarah": document_texts["sarah"][:10],
        "solutions": paragraphs[2:10],
        "platt": [
            article_paragraph
            for row_index, article_paragraph in enumerate(document_texts["platt"])
            if 7 <= row_index <= 22 and row_index != 10
        ],
        "human": [
            article_paragraph
            for article_paragraph in document_texts["human"][1:]
            if not re.search(
                "(?i)entirely by|no chatgpt|written by|wrote this|writing this|no external tools|human being",
                article_paragraph,
            )
        ],
    }
    manifest = []
    for page_name, text_lines in sampled_indices.items():
        class_label = int(page_name != "human")
        extracted_text = strip_disclosures("\n".join(text_lines))
        input_row = example(
            ("published_seen_host" if page_name == "sarah" else "published")
            if class_label
            else "declared",
            uid("host:" + domain(page_urls[page_name])),
            "en",
            extracted_text,
            class_label,
            "ChatGPT" if class_label else "human",
            "article",
            "technology",
            "locked",
        )
        manifest.append(
            dict(
                id=input_row["id"],
                url=page_urls[page_name],
                proof=page_urls["author" if page_name == "sarah" else page_name],
                extraction=page_name,
                sha256=sha(extracted_text),
                chars=len(extracted_text),
                evidence="author disclosure",
                label=class_label,
            )
        )
        yield input_row
    pd.DataFrame(manifest).to_csv(results_dir / "pages.csv", index=False)


def prepare():
    duplicate_index = Index()
    for file_path in [
        dataset_dir / "public.jsonl",
        dataset_dir / "external.jsonl",
        dataset_dir / "archive.jsonl",
        "data/processed/dataset.jsonl",
        "data/processed/detector/train.jsonl",
    ]:
        for document_record in read(file_path):
            duplicate_index.add(document_record["text"], True)
    data_items = []
    summary_rows = []
    for directory_path, field_names in hard_sources.items():
        document_groups = {}
        for row_index, category_index in enumerate(field_names):
            source_path = dataset_dir / "ruhard" / (category_index + ".json")
            summary_rows.append(
                dict(file=category_index, rev=source_revision, sha256=digest(source_path))
            )
            for document_record in pd.read_json(source_path).to_dict("records"):
                group_id = uid(directory_path + str(document_record["id"]))
                data_kind = [
                    "original",
                    "generated",
                    document_record.get("paraphrasing_type", "paraphrase"),
                ][row_index]
                document_groups.setdefault(group_id, []).append(
                    example(
                        directory_path,
                        group_id,
                        "ru",
                        document_record["text"],
                        int(row_index > 0),
                        str(document_record.get("model", "human")),
                        data_kind,
                        directory_path,
                        "locked",
                    )
                )
        for document_rows in document_groups.values():
            group_start = len(duplicate_index.documents)
            if len(document_rows) != 3 or any(
                duplicate_index.add(document_record["text"], group_start=group_start)
                for document_record in document_rows
            ):
                continue
            data_items += document_rows
    for input_row in new_pages():
        assert not duplicate_index.add(input_row["text"])
        data_items.append(input_row)
    for document_record in read("data/processed/detector/web.jsonl"):
        if document_record["label"] and document_record["label_confidence"] == "Gold":
            data_items.append(
                example(
                    "previous_web",
                    uid("p" + document_record["domain"]),
                    "en",
                    document_record["text"],
                    1,
                    document_record["generator"],
                    "article",
                    "web",
                    "locked",
                )
            )
    for document_record in read(dataset_dir / "own.jsonl"):
        if document_record["arm"] == "test":
            data_items.append(document_record)
    pd.DataFrame(summary_rows).to_csv(results_dir / "ruhard_sources.csv", index=False)
    write(dataset_dir / "practical.jsonl", data_items)
    print(pd.DataFrame(data_items).groupby(["source", "label"]).size())


if __name__ == "__main__" and "prepare" in sys.argv:
    prepare()
