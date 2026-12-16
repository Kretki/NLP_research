import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

run_config = json.loads(Path("configs/run.json").read_text())
random_seed = run_config["seed"]
raw_data_dir = Path("data/raw")
processed_dir = Path("data/processed")
generated_dir = Path("data/generated")
qwen_small_model = "Qwen3.5-0.8B"
qwen_instruct_model = "Qwen2.5-0.5B-Instruct"
granite_model = "granite-3.1-1b-a400m-instruct"
pythia_model = "pythia-410m"


def read(file_path):
    with (gzip.open if str(file_path).endswith(".gz") else open)(
        file_path, "rt", encoding="utf8"
    ) as input_stream:
        for input_line in input_stream:
            yield json.loads(input_line)


def write(file_path, document_rows):
    file_path = Path(file_path)
    temporary_file = file_path.with_suffix(".tmp")
    with temporary_file.open("w", encoding="utf8") as output_stream:
        for document_record in document_rows:
            output_stream.write(json.dumps(document_record, ensure_ascii=False) + "\n")
    temporary_file.replace(file_path)


def sha(hash_input):
    return hashlib.sha256(hash_input.encode("utf8")).hexdigest()


def norm(text_content):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text_content)).strip()


def domain(page_url):
    hostname = (urlsplit(page_url).hostname or "").lower().split(".")
    return ".".join(
        hostname[
            -(3 if ".".join(hostname[-2:]) in {"co.uk", "com.au", "co.nz", "co.za", "com.br"} else 2) :
        ]
    )


def lang(text_content):
    letter_count = sum(map(str.isalpha, text_content)) or 1
    if len(re.findall("[а-яёА-ЯЁ]", text_content)) / letter_count > 0.6:
        return "ru"
    if len(re.findall("[a-zA-Z]", text_content)) / letter_count > 0.8:
        return "en"
    return "other"


def shingles(text_content):
    word_list = re.findall(r"\w+", text_content.casefold())
    return set(zip(word_list, word_list[1:], word_list[2:], word_list[3:]))


def clean(text_content):
    return (
        len(text_content) >= 250
        and "\ufffd" not in text_content
        and sum(character.isalpha() for character in text_content) / len(text_content) > 0.70
        and not re.search(
            r"(?i)www\.|https?://|@|copyright|privacy policy|cookies?|sign up|log in|read more|all rights|translator|translate this|add to cart|subscribe|shipping|order now|in stock|click here|\d{7}|lorem ipsum|[{}<>]|\.\.\.",
            text_content,
        )
        and len(set(text_content.lower().split())) / len(text_content.split()) > 0.48
    )


def excerpt(document_text, character_limit=455):
    text_content = norm(document_text)
    end_positions = [
        boundary_match.end()
        for boundary_match in re.finditer(r"[.!?](?=\s|$)", text_content[:character_limit])
    ]
    return text_content[: end_positions[-1]] if end_positions else ""


def record(source_name, source_index, page_url, article_text, dataset_split, crawl_timestamp=None):
    source_key = sha(page_url)[:18]
    return dict(
        id=source_key,
        source=source_name,
        source_url=page_url,
        source_document_id=source_key,
        topic_id=source_key,
        domain=domain(page_url),
        row=source_index,
        split=dataset_split,
        crawl_date=crawl_timestamp,
        publication_date=None,
        lang=lang(article_text),
        label=0,
        text=article_text,
        text_hash=sha(article_text),
        length_chars=len(article_text),
        generator="human",
        generator_family="human",
        generation_type="original",
        label_confidence="historical" if crawl_timestamp else "translated",
        provenance="CC archived before 2020" if crawl_timestamp else "FLORES passage via Belebele",
    )


def prepare():
    document_rows, web_rows = [], []
    used_ids = set()
    signatures = set()

    def distinct(text_content):
        text_shingles = shingles(text_content)
        if not text_shingles or len(text_shingles & signatures) / len(text_shingles) > 0.18:
            return False
        signatures.update(text_shingles)
        return True

    english_source = enumerate(read(next(raw_data_dir.glob("c4-train*gz"))))
    russian_source = enumerate(read(raw_data_dir / "rus_Cyrl.jsonl"))
    for dataset_split, (en_count, ru_count) in run_config["n_groups"].items():
        document_group = []
        for row_index, source_row in english_source:
            site_domain = domain(source_row["url"])
            text_content = excerpt(source_row["text"])
            if (
                not site_domain
                or site_domain in used_ids
                or not clean(text_content)
                or lang(text_content) != "en"
                or not distinct(text_content)
            ):
                continue
            used_ids.add(site_domain)
            document_group.append(
                record(
                    "c4",
                    row_index,
                    source_row["url"],
                    text_content,
                    dataset_split,
                    source_row["timestamp"],
                )
            )
            if len(document_group) == en_count:
                break
        for row_index, source_row in russian_source:
            text_content = excerpt(source_row["flores_passage"])
            if (
                source_row["link"] in used_ids
                or not clean(text_content)
                or lang(text_content) != "ru"
                or not distinct(text_content)
            ):
                continue
            used_ids.add(source_row["link"])
            document_group.append(
                record("belebele", row_index, source_row["link"], text_content, dataset_split)
            )
            if len(document_group) == en_count + ru_count:
                break
        assert len(document_group) == en_count + ru_count
        document_rows += document_group
    document_rows.sort(key=lambda document_record: sha(str(random_seed) + document_record["id"]))
    write(processed_dir / "originals.jsonl", document_rows)
    for dataset_split, target_count in run_config["web"].items():
        document_group = []
        for row_index, source_row in english_source:
            site_domain = domain(source_row["url"])
            text_content = norm(source_row["text"])
            if (
                not site_domain
                or site_domain in used_ids
                or "wiki" in site_domain
                or not 540 <= len(text_content) <= 3500
            ):
                continue
            if (
                not clean(text_content)
                or lang(text_content) != "en"
                or len(re.findall(r"[.!?] ", text_content)) < 5
                or not text_content.endswith((".", "!", "?"))
                or not distinct(text_content)
            ):
                continue
            used_ids.add(site_domain)
            document_record = record(
                "c4", row_index, source_row["url"], text_content, dataset_split, source_row["timestamp"]
            )
            document_record["archive"] = (
                "https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00000-of-01024.json.gz#row="
                + str(row_index)
            )
            document_group.append(document_record)
            if len(document_group) == target_count:
                break
        web_rows += document_group
    write(processed_dir / "archive.jsonl", web_rows)


if __name__ == "__main__":
    prepare()
