import hashlib
import io
import json
import subprocess
import time
from pathlib import Path

import pyarrow.parquet as pq

from detector.data import write

raw_data_dir = Path("data/raw/detector")
dataset_url = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/af9c13333eb981300149d5ca60a8e9d659b276b9/data/rus_Cyrl/train/000_00000.parquet"


def block(section_name, byte_limit):
    time.sleep(0.5)
    return subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--range",
            section_name,
            "--retry",
            "2",
            "--max-filesize",
            str(byte_limit),
            "--max-time",
            "60",
            dataset_url,
        ]
    )


def main():
    Path("data/manifests/detector").mkdir(exist_ok=True, parents=True)
    raw_data_dir.mkdir(exist_ok=True, parents=True)
    file_path = raw_data_dir / "fw.footer"
    if not file_path.exists():
        file_path.write_bytes(block("-8388608", 8388608))
    file_bytes = file_path.read_bytes()
    trailing_text = file_bytes[-8 - int.from_bytes(file_bytes[-8:-4], "little") :]
    metadata = pq.ParquetFile(io.BytesIO(trailing_text))
    download_log = []
    for row_group_index in [180, 660, 150, 240]:
        destination = raw_data_dir / f"ru-{row_group_index}.jsonl"
        start_offset = metadata.metadata.row_group(row_group_index).column(0).dictionary_page_offset
        stop_position = (
            metadata.metadata.row_group(row_group_index + 9).column(0).dictionary_page_offset
        )
        assert 0 < stop_position - start_offset < 50_000_000
        if not destination.exists():
            read_buffer = block(f"{start_offset}-{stop_position - 1}", stop_position - start_offset)
            assert len(read_buffer) == stop_position - start_offset
            temporary_file = destination.with_suffix(".sparse")
            with temporary_file.open("wb") as output_stream:
                output_stream.write(b"PAR1")
                output_stream.seek(start_offset)
                output_stream.write(read_buffer)
                output_stream.write(trailing_text)
            parquet_reader = pq.ParquetFile(temporary_file).read_row_groups(
                range(row_group_index, row_group_index + 9),
                columns=["id", "date", "text", "url", "dump", "language_score"],
            )
            assert parquet_reader.num_rows == 9000
            write(destination, parquet_reader.to_pylist())
            temporary_file.unlink()
        download_log.append(
            dict(
                source=dataset_url,
                groups=[row_group_index, row_group_index + 8],
                file=str(destination),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
            )
        )
        print(download_log[-1], flush=True)
    Path("data/manifests/detector/ranges.json").write_text(json.dumps(download_log, indent=2))


if __name__ == "__main__":
    main()
