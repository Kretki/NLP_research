import argparse
from datetime import datetime

import pyarrow.parquet as pq

from detector.data import write


def rows(file_paths):
    for file_path in file_paths:
        parquet_reader = pq.ParquetFile(file_path)
        field_names = set(parquet_reader.schema_arrow.names)
        crawl_date = next(
            (
                field_name
                for field_name in ("date", "timestamp", "crawl_date")
                if field_name in field_names
            ),
            None,
        )
        if not crawl_date or not {"url", "text"} <= field_names:
            raise ValueError(f"В файле {file_path} отсутствуют дата обхода, URL или текст.")
        for row_batch in parquet_reader.iter_batches(
            batch_size=512, columns=[crawl_date, "url", "text"]
        ):
            for document_record in row_batch.to_pylist():
                crawl_timestamp = document_record[crawl_date]
                if not crawl_timestamp or not document_record["text"] or not document_record["url"]:
                    continue
                timestamp = (
                    crawl_timestamp
                    if isinstance(crawl_timestamp, datetime)
                    else datetime.fromisoformat(str(crawl_timestamp))
                )
                yield dict(
                    url=document_record["url"],
                    text=document_record["text"],
                    timestamp=timestamp.isoformat(),
                )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument("shards", nargs="+")
    arguments = argument_parser.parse_args()
    write(arguments.output, rows(arguments.shards))
