"""Small deterministic samples from dated English shards and the Russian test shard."""

import io
import json
import random
import re
import subprocess
import time

import pyarrow.parquet as pq

from detector.data import RAW, SEED, write
from detector.torch_model import digest

REV = "9bb295ddab0e05d785b879661af7260fed5140fc"
DUMPS = ["2018-26", "2019-26", "2020-24", "2021-25", "2022-27", "2023-23", "2024-26", "2025-26"]
DEST = RAW / "fw_sample"


def request(url, br, max_bytes):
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
            br,
            url,
        ]
    )


def extract(dump):
    url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/{REV}/data/CC-MAIN-{dump}/000_00000.parquet"
    out = DEST / (dump + ".jsonl")
    log = DEST / (dump + ".json")
    if log.exists() and out.exists() and digest(out) == json.loads(log.read_text())["sha256"]:
        return
    header = subprocess.check_output(
        ["curl", "-fsSI", "--max-time", "30", "--retry", "2", url]
    ).decode()
    size = int(re.search(r"(?im)^x-linked-size: (\d+)", header)[1])
    tail = request(url, "-8388608", 8388608)
    assert tail[-4:] == b"PAR1"
    n = int.from_bytes(tail[-8:-4], "little") + 8
    footer = tail[-n:] if n <= len(tail) else request(url, f"-{n}", n)
    meta = pq.ParquetFile(io.BytesIO(footer))
    i = random.Random(SEED + int(dump[:4])).randrange(meta.num_row_groups - 3)
    col = meta.metadata.row_group(i).column(0)
    start = col.dictionary_page_offset or col.data_page_offset
    g = meta.metadata.row_group(i + 3)
    last = g.column(g.num_columns - 1)
    end = (last.dictionary_page_offset or last.data_page_offset) + last.total_compressed_size
    data = request(url, f"{start}-{end - 1}", end - start)
    assert len(data) == end - start
    # Sparse local container, only the downloaded row groups are read.
    tmp = DEST / (dump + ".partial")
    with tmp.open("wb") as f:
        f.write(b"PAR1")
        f.seek(start)
        f.write(data)
        f.seek(size - n)
        f.write(footer)
    rows = (
        pq.ParquetFile(tmp)
        .read_row_groups(
            range(i, i + 4), columns=["text", "url", "date", "id", "dump", "language", "language_score"]
        )
        .to_pylist()
    )
    assert all(r["dump"] == "CC-MAIN-" + dump for r in rows)
    write(out, rows)
    tmp.unlink()
    log.write_text(
        json.dumps(
            dict(dump=dump, url=url, groups=[i, i + 3], rows=len(rows), sha256=digest(out)), indent=2
        )
    )
    print(dump, i, len(rows), flush=True)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    for dump in DUMPS:
        try:
            extract(dump)
        except Exception as e:
            print(dump, repr(e), flush=True)
