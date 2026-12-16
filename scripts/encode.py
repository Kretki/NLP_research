import argparse

from detector.data import processed_dir, read
from detector.neural import encode

if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("kind", choices=["base", "judge"])
    argument_parser.add_argument("--partial", action="store_true")
    argument_parser.add_argument("--test", action="store_true")
    argument_parser.add_argument("--limit", type=int)
    arguments = argument_parser.parse_args()
    document_pairs = processed_dir / ("partial.jsonl" if arguments.partial else "pairs.jsonl")
    document_rows = [
        document_record
        for document_record in [*read(document_pairs), *read(processed_dir / "web.jsonl")]
        if (document_record["split"] in ("test", "web_test", "silver")) == arguments.test
        and not (document_record["split"] == "train" and arguments.kind == "judge")
    ]
    if arguments.test:
        document_rows.extend(read(processed_dir / "controlled.jsonl"))
    encode(document_rows[: arguments.limit], arguments.kind)
