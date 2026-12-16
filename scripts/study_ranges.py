"""Выборочное чтение групп Parquet."""

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq


def main():
    output_path = Path("data/study/russian.jsonl")
    metadata = json.loads(Path("data/study/metadata/fw2.json").read_text())
    lookup_key = "data/rus_Cyrl/train/000_00001.parquet"
    file_size = metadata["files"][lookup_key]
    page_url = (
        f"https://huggingface.co/datasets/{metadata['repo']}/resolve/{metadata['rev']}/{lookup_key}"
    )

    def get(start_offset, end_offset):
        read_buffer = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "170",
                "--retry",
                "2",
                "--range",
                f"{start_offset}-{end_offset - 1}",
                "--max-filesize",
                str(end_offset - start_offset),
                page_url,
            ]
        )
        assert len(read_buffer) == end_offset - start_offset
        return read_buffer

    footer_tail = get(file_size - 2**22, file_size)
    assert footer_tail[-4:] == b"PAR1"
    footer_bytes = int.from_bytes(footer_tail[-8:-4], "little") + 8
    footer_buffer = (
        footer_tail[-footer_bytes:]
        if footer_bytes <= len(footer_tail)
        else get(file_size - footer_bytes, file_size)
    )
    parquet_file = pq.ParquetFile(io.BytesIO(footer_buffer))
    total_count = 0
    temporary_path = output_path.with_suffix(".partial")
    with (
        temporary_path.open("wb") as output_stream,
        output_path.with_suffix(".tmp").open("w") as metadata_stream,
    ):
        output_stream.write(b"PAR1")
        output_stream.seek(file_size - footer_bytes)
        output_stream.write(footer_buffer)
        for row_group_index in range(0, parquet_file.num_row_groups):
            row_group = parquet_file.metadata.row_group(row_group_index)
            first_column = row_group.column(0)
            last_column = row_group.column(row_group.num_columns - 1)
            start_offset = first_column.dictionary_page_offset or first_column.data_page_offset
            end_offset = (
                last_column.dictionary_page_offset or last_column.data_page_offset
            ) + last_column.total_compressed_size
            if end_offset - start_offset > 410_000_000:
                raise ValueError(
                    f"Группа строк занимает {end_offset - start_offset} байт при лимите 410 000 000 байт."
                )
            print(row_group_index, row_group.num_rows, end_offset - start_offset, flush=True)
            output_stream.seek(start_offset)
            output_stream.write(get(start_offset, end_offset))
            output_stream.flush()
            data_block = pq.ParquetFile(temporary_path).read_row_group(
                row_group_index, columns=["id", "url", "date", "text", "dump", "language_score"]
            )
            for input_row in data_block.to_pylist():
                if str(input_row["date"])[:4] < "2020":
                    print(json.dumps(input_row, ensure_ascii=False, default=str), file=metadata_stream)
                    total_count += 1
            if total_count >= 30000:
                break
    temporary_path.unlink()
    output_path.with_suffix(".tmp").replace(output_path)
    output_path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                url=page_url,
                groups=[0, row_group_index],
                rows=total_count,
                sha256=hashlib.sha256(output_path.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
