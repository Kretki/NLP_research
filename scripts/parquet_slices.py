"""Normalize dated local FineWeb or FineWeb2 Parquet shards before sampling."""

import argparse
from datetime import datetime

import pyarrow.parquet as pq

from detector.data import write


def rows(paths):
    for path in paths:
        f = pq.ParquetFile(path)
        fields = set(f.schema_arrow.names)
        date = next((k for k in ("date", "timestamp", "crawl_date") if k in fields), None)
        if not date or not {"url", "text"} <= fields:
            raise ValueError(f"No reliable crawl time, URL or text in {path}")
        for batch in f.iter_batches(batch_size=512, columns=[date, "url", "text"]):
            for r in batch.to_pylist():
                stamp = r[date]
                if not stamp or not r["text"] or not r["url"]:
                    continue
                when = stamp if isinstance(stamp, datetime) else datetime.fromisoformat(str(stamp))
                yield dict(url=r["url"], text=r["text"], timestamp=when.isoformat())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("shards", nargs="+")
    a = p.parse_args()
    write(a.output, rows(a.shards))
