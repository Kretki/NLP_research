"""Read four small historical blocks of FineWeb2 training data, by HTTP range."""

import hashlib
import io
import json
import subprocess
import time
from pathlib import Path

import pyarrow.parquet as pq

from detector.data import write

ROOT = Path("data/raw/detector")
URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/af9c13333eb981300149d5ca60a8e9d659b276b9/data/rus_Cyrl/train/000_00000.parquet"


def block(section, limit):
    time.sleep(0.5)
    return subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--range",
            section,
            "--retry",
            "2",
            "--max-filesize",
            str(limit),
            "--max-time",
            "60",
            URL,
        ]
    )


def main():
    Path("data/manifests/detector").mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    file = ROOT / "fw.footer"
    if not file.exists():
        file.write_bytes(block("-8388608", 8388608))
    raw = file.read_bytes()
    tail = raw[-8 - int.from_bytes(raw[-8:-4], "little") :]
    meta = pq.ParquetFile(io.BytesIO(tail))
    log = []
    for i in [180, 660, 150, 240]:
        dest = ROOT / f"ru-{i}.jsonl"
        start = meta.metadata.row_group(i).column(0).dictionary_page_offset
        stop = meta.metadata.row_group(i + 9).column(0).dictionary_page_offset
        assert 0 < stop - start < 50_000_000
        if not dest.exists():
            buf = block(f"{start}-{stop - 1}", stop - start)
            assert len(buf) == stop - start
            tmp = dest.with_suffix(".sparse")
            with tmp.open("wb") as f:
                f.write(b"PAR1")
                f.seek(start)
                f.write(buf)
                f.write(tail)
            t = pq.ParquetFile(tmp).read_row_groups(
                range(i, i + 9), columns=["id", "date", "text", "url", "dump", "language_score"]
            )
            assert t.num_rows == 9000
            write(dest, t.to_pylist())
            tmp.unlink()
        log.append(
            dict(
                source=URL,
                groups=[i, i + 8],
                file=str(dest),
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            )
        )
        print(log[-1], flush=True)
    Path("data/manifests/detector/ranges.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
