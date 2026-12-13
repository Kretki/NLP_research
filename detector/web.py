"""Research only. Never imported by predict.py."""

import html
import ipaddress
import re
import socket
import time
import urllib.request
from urllib.parse import urlsplit

from lxml import html as dom

from .data import PROC, RAW, norm, read, record, sha, write


def extract(markup):
    root = dom.fromstring(markup, parser=dom.HTMLParser(no_network=True))
    for el in root.xpath(
        "//script|//style|//nav|//footer|//header|//aside|//form|//noscript|//iframe|//*[@hidden]"
    ):
        el.drop_tree()
    boxes = root.xpath("//article") or root.xpath("//main") or [root]
    box = max(boxes, key=lambda el: len(el.text_content()))
    parts = [norm(p.text_content()) for p in box.xpath(".//p|.//li[not(.//p)]|.//h2")]
    text = "\n".join(
        x
        for x in parts
        if x and not re.search("(?i)accept all cookies|subscribe to our newsletter|cookie policy", x)
    )
    return text or norm(box.text_content())


def check_url(url):
    u = urlsplit(url)
    if (
        u.scheme not in ("http", "https")
        or not u.hostname
        or u.username
        or u.password
        or u.port not in (None, 80, 443)
    ):
        raise ValueError("Only public HTTP(S) pages")
    for addr in socket.getaddrinfo(u.hostname, u.port or 443):
        if not ipaddress.ip_address(addr[4][0]).is_global:
            raise ValueError("Local address")


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url):
    check_url(url)
    RAW.mkdir(parents=True, exist_ok=True)
    cache = RAW / (sha(url) + ".html")
    if not cache.exists():
        time.sleep(1.5)
        req = urllib.request.Request(url, headers={"User-Agent": "NLPResearch/1.0"})
        with urllib.request.build_opener(Redirect).open(req, timeout=12) as res:
            if res.headers.get_content_type() != "text/html":
                raise ValueError("Expected HTML")
            b = res.read(4_000_001)
            if len(b) > 4_000_000:
                raise ValueError("Page too large")
            text = b.decode(res.headers.get_content_charset() or "utf8", errors="replace")
            cache.write_text(text, encoding="utf8")
    return cache.read_text(encoding="utf8")


def strip_disclosures(text):
    return " ".join(
        s
        for s in re.split(r"(?<=[.!?])\s+", norm(text))
        if not re.search(
            r"(?i)written (entirely )?by (an? )?(ai|chatgpt|claude)|created by Claude|blog content is also AI-generated|every post is an example of AI-generated|as an AI language model|текст (?:написан|создан) (?:нейросетью|ChatGPT)",
            s,
        )
    )


# Exclude catalogues, aggregated listings, broken extraction and ambiguous pages
# flagged in the manual review of the provisional C4 samples before scoring.
EXCLUDE = {
    199,
    203,
    212,
    215,
    216,
    221,
    238,
    247,
    250,
    254,
    260,
    278,
    283,
    285,
    287,
    306,
    308,
    329,
    336,
    339,
    341,
    346,
    364,
    375,
    383,
    388,
    391,
    392,
    393,
    437,
    451,
    462,
    468,
    470,
    477,
    480,
    492,
    502,
    527,
    537,
    546,
    558,
    568,
    573,
    574,
    579,
    595,
    597,
    611,
}
CATEGORIES = {
    "news": "news|report|announced|police|minister|president|election",
    "technology": "software|technology|server|computer|usb|digital|data|code",
    "science": "scientific|research|study|university|planet|science",
    "health": "patient|health|doctor|hospital|treatment|medical",
    "sports": "game|coach|football|playoffs?|soccer|boxing",
    "food": "food|bake|recipes?|kitchen|dinner|cook",
    "travel": "travel|visitors?|trip|island|holiday|hotel",
    "education": "school|students?|teacher|lesson|education",
    "commerce": "customers?|company|market|business|clients?|sales?",
    "personal": "my|me|mine|our family",
}


def topic(s):
    return next((k for k, v in CATEGORIES.items() if re.search(r"\b(" + v + r")\b", s, re.I)), "other")


def prepare():
    rows = []
    for r in read(PROC / "archive.jsonl"):
        if r["row"] in EXCLUDE:
            continue
        s = strip_disclosures(r["text"])
        rows.append(
            dict(
                r,
                text=s,
                text_hash=sha(s),
                length_chars=len(s),
                topic=topic(s),
                extraction="C4 plaintext, whitespace collapsed",
            )
        )
    for i, x in enumerate(read(RAW / "disclosures.jsonl")):
        s = strip_disclosures(" ".join(x["parts"]))
        r = record("published", i, x["source_url"], s, x["split"])
        if r["domain"] == "wordpress.com":
            r["domain"] = urlsplit(x["source_url"]).hostname
        rows.append(
            dict(
                r,
                label=1,
                topic=x["topic"],
                generator=x["generator"],
                generator_family=x["generator"].split()[0],
                label_confidence="Silver" if x["split"] == "silver" else "Gold",
                provenance=x["provenance"],
                generation_type="published",
                archive=None,
                extraction="manual paragraph selection from rendered article, outside byline",
                selectors=[
                    dict(words=len(y.split()), hash=sha(y), start=" ".join(y.split()[:5]))
                    for y in x["parts"]
                ],
                with_disclosure=x["disclosure"] + " " + " ".join(x["parts"]),
            )
        )
    assert len({r["domain"] for r in rows}) == len(rows)
    write(PROC / "web.jsonl", rows)
    write(
        "data/manifests/web.jsonl",
        ({k: v for k, v in r.items() if k not in ("text", "with_disclosure")} for r in rows),
    )
    controlled = []
    for x in read("data/controlled.jsonl"):
        page = (
            "<nav>Home</nav><article>"
            + "".join("<p>" + html.escape(p) + "</p>" for p in x["text"].split("\n"))
            + "</article><footer>Copyright</footer>"
        )
        s = norm(extract(page))
        assert s == norm(x["text"])
        controlled.append(
            dict(
                x,
                text=s,
                split="controlled",
                source="controlled",
                domain="local",
                label=1,
                generation_type="topic",
                generator="GPT-6",
                text_hash=sha(s),
                length_chars=len(s),
            )
        )
    write(PROC / "controlled.jsonl", controlled)


if __name__ == "__main__":
    prepare()
