"""Reviewed HTML paragraph boundaries. Never include a disclosure in the model text."""

import re
from pathlib import Path

from detector.data import RAW, domain, norm, read, record, sha, shingles, write
from detector.web import extract, topic
from scripts.corpus import D, M, previous

# Zero-based text lines after HTML extraction. End is exclusive.
LOCATORS = {
    4: (11, 28, 10, "Written by ChatGPT", "ChatGPT"),
    9: (1, 9, 0, "composed by Claude", "Claude"),
    11: (1, 30, 0, "completely written by Claude", "Claude"),
    12: (1, 19, 0, "written by Claude", "Claude"),
    13: (1, 22, 0, "written by Claude Code", "Claude"),
    16: (95, 109, 94, "written by ChatGPT", "ChatGPT"),
    17: (6, 12, 3, "what ChatGPT came up with", "ChatGPT"),
    3: (6, 12, 51, "minor amendments", "ChatGPT"),
    10: (0, 16, 37, "first draft of this post was written by Claude", "Claude"),
}
SKIP = {
    2,
    5,
    6,
    11,
    15,
    19,
    22,
    24,
    26,
    29,
    30,
    31,
    32,
    33,
    34,
    37,
    39,
    40,
    43,
    52,
    55,
    58,
    60,
    62,
    66,
    68,
    69,
    71,
    72,
    73,
    75,
    79,
    81,
    83,
    84,
    86,
    88,
    91,
    94,
    98,
    101,
    103,
    106,
    107,
    108,
    116,
    118,
    120,
    122,
    124,
    125,
    129,
}


def build():
    urls = Path("configs/holdout_urls.txt").read_text().splitlines()
    allrows = list(read(D / "originals.jsonl")) + list(previous())
    used = {domain(x["source_url"]) for x in allrows}
    known = set().union(*(shingles(x["text"]) for x in allrows))
    out = []
    for j, r in enumerate(x for x in allrows if x["split"] == "test_human" and x["lang"] == "en"):
        if j >= 130 or j in SKIP:
            continue
        out.append(
            dict(
                r,
                topic=topic(r["text"]),
                archive="https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00000-of-01024.json.gz#row="
                + str(r["row"]),
            )
        )
    for i, (a, b, ev, proof, model) in LOCATORS.items():
        url = urls[i]
        html = (RAW / (sha(url) + ".html")).read_text()
        lines = extract(html).splitlines()
        assert proof in lines[ev] and not a <= ev < b
        s = norm(" ".join(lines[a:b]))
        assert not re.search(r"(?i)written by (?:chatgpt|claude)|composed by claude|https?://", s)
        assert len(s) > 400 and len(shingles(s) & known) < 0.20 * len(shingles(s))
        assert domain(url) not in used
        used.add(domain(url))
        known.update(shingles(s))
        level = "Silver" if i in (3, 10) else "Gold"
        r = record("published", i, url, s, "test_web")
        r.update(
            label=1,
            generator=model,
            generator_family=model,
            generation_type="published",
            label_confidence=level,
            provenance="article-specific disclosure",
            evidence=proof,
            evidence_line=ev,
            body_range=[a, b],
            html_sha256=sha(html),
            topic=topic(s),
        )
        out.append(r)
        print(i, level, len(s))
    print("archived controls", sum(not x["label"] for x in out))
    write(D / "web.jsonl", out)
    write(M / "web.jsonl", [{k: v for k, v in x.items() if k != "text"} for x in out])


if __name__ == "__main__":
    build()
