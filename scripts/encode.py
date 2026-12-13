import argparse

from detector.data import PROC, read
from detector.neural import encode

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["base", "judge"])
    p.add_argument("--partial", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    pairs = PROC / ("partial.jsonl" if args.partial else "pairs.jsonl")
    rows = [
        r
        for r in [*read(pairs), *read(PROC / "web.jsonl")]
        if (r["split"] in ("test", "web_test", "silver")) == args.test
        and not (r["split"] == "train" and args.kind == "judge")
    ]
    if args.test:
        rows.extend(read(PROC / "controlled.jsonl"))
    encode(rows[: args.limit], args.kind)
