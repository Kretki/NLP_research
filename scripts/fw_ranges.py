import io
import json
import random
import re
import subprocess
import time

import pyarrow.parquet as pq

from detector.data import random_seed, raw_data_dir, write
from detector.torch_model import digest

source_revision = "9bb295ddab0e05d785b879661af7260fed5140fc"
crawl_snapshots = [
    "2018-26",
    "2019-26",
    "2020-24",
    "2021-25",
    "2022-27",
    "2023-23",
    "2024-26",
    "2025-26",
]
output_dir = raw_data_dir / "fw_sample"


def request(page_url, branch_key, max_bytes):
    time.sleep(0.5)
    return subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "80",
            "--max-filesize",
            str(max_bytes),
            "--range",
            branch_key,
            page_url,
        ]
    )


def extract(snapshot_name):
    page_url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/{source_revision}/data/CC-MAIN-{snapshot_name}/000_00000.parquet"
    output_path = output_dir / (snapshot_name + ".jsonl")
    log_path = output_dir / (snapshot_name + ".json")
    if (
        log_path.exists()
        and output_path.exists()
        and digest(output_path) == json.loads(log_path.read_text())["sha256"]
    ):
        return
    csv_header = subprocess.check_output(
        ["curl", "-fsSI", "--max-time", "30", "--retry", "2", page_url]
    ).decode()
    input_size = int(re.search(r"(?im)^x-linked-size: (\d+)", csv_header)[1])
    trailing_text = request(page_url, "-8388608", 8388608)
    assert trailing_text[-4:] == b"PAR1"
    footer_size = int.from_bytes(trailing_text[-8:-4], "little") + 8
    footer_text = (
        trailing_text[-footer_size:]
        if footer_size <= len(trailing_text)
        else request(page_url, f"-{footer_size}", footer_size)
    )
    metadata = pq.ParquetFile(io.BytesIO(footer_text))
    random_index = random.Random(random_seed + int(snapshot_name[:4])).randrange(
        metadata.num_row_groups - 3
    )
    parquet_column = metadata.metadata.row_group(random_index).column(0)
    start_offset = parquet_column.dictionary_page_offset or parquet_column.data_page_offset
    row_group = metadata.metadata.row_group(random_index + 3)
    last_position = row_group.column(row_group.num_columns - 1)
    end_offset = (
        last_position.dictionary_page_offset or last_position.data_page_offset
    ) + last_position.total_compressed_size
    input_data = request(page_url, f"{start_offset}-{end_offset - 1}", end_offset - start_offset)
    assert len(input_data) == end_offset - start_offset
    # Читаются только загруженные группы строк.
    temporary_file = output_dir / (snapshot_name + ".partial")
    with temporary_file.open("wb") as output_stream:
        output_stream.write(b"PAR1")
        output_stream.seek(start_offset)
        output_stream.write(input_data)
        output_stream.seek(input_size - footer_size)
        output_stream.write(footer_text)
    document_rows = (
        pq.ParquetFile(temporary_file)
        .read_row_groups(
            range(random_index, random_index + 4),
            columns=["text", "url", "date", "id", "dump", "language", "language_score"],
        )
        .to_pylist()
    )
    assert all(
        document_record["dump"] == "CC-MAIN-" + snapshot_name for document_record in document_rows
    )
    write(output_path, document_rows)
    temporary_file.unlink()
    log_path.write_text(
        json.dumps(
            dict(
                dump=snapshot_name,
                url=page_url,
                groups=[random_index, random_index + 3],
                rows=len(document_rows),
                sha256=digest(output_path),
            ),
            indent=2,
        )
    )
    print(snapshot_name, random_index, len(document_rows), flush=True)


if __name__ == "__main__":
    output_dir.mkdir(exist_ok=True)
    for snapshot_name in crawl_snapshots:
        try:
            extract(snapshot_name)
        except Exception as caught_error:
            print(snapshot_name, repr(caught_error), flush=True)
