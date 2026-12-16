"""Сетевая загрузка и извлечение текста."""

import html
import ipaddress
import re
import socket
import time
import urllib.request
from urllib.parse import urlsplit

from lxml import html as dom

from .data import norm, processed_dir, raw_data_dir, read, record, sha, write


def extract(markup_text):
    html_root = dom.fromstring(markup_text, parser=dom.HTMLParser(no_network=True))
    for html_element in html_root.xpath(
        "//script|//style|//nav|//footer|//header|//aside|//form|//noscript|//iframe|//*[@hidden]"
    ):
        html_element.drop_tree()
    content_elements = html_root.xpath("//article") or html_root.xpath("//main") or [html_root]
    content_element = max(content_elements, key=lambda html_element: len(html_element.text_content()))
    text_parts = [
        norm(paragraph_node.text_content())
        for paragraph_node in content_element.xpath(".//p|.//li[not(.//p)]|.//h2")
    ]
    document_text = "\n".join(
        text_part
        for text_part in text_parts
        if text_part
        and not re.search("(?i)accept all cookies|subscribe to our newsletter|cookie policy", text_part)
    )
    return document_text or norm(content_element.text_content())


def check_url(page_url):
    parsed_url = urlsplit(page_url)
    if (
        parsed_url.scheme not in ("http", "https")
        or not parsed_url.hostname
        or parsed_url.username
        or parsed_url.password
        or parsed_url.port not in (None, 80, 443)
    ):
        raise ValueError("Допускаются только общедоступные страницы HTTP и HTTPS.")
    for ip_address in socket.getaddrinfo(parsed_url.hostname, parsed_url.port or 443):
        if not ipaddress.ip_address(ip_address[4][0]).is_global:
            raise ValueError("Загрузка с локального адреса запрещена.")


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        redirect_handler,
        http_request,
        response_stream,
        status_code,
        status_message,
        http_headers,
        redirect_url,
    ):
        check_url(redirect_url)
        return super().redirect_request(
            http_request, response_stream, status_code, status_message, http_headers, redirect_url
        )


def fetch(page_url):
    check_url(page_url)
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_data_dir / (sha(page_url) + ".html")
    if not cache_path.exists():
        time.sleep(1.5)
        http_request = urllib.request.Request(page_url, headers={"User-Agent": "NLPResearch/1.0"})
        with urllib.request.build_opener(Redirect).open(http_request, timeout=12) as http_response:
            if http_response.headers.get_content_type() != "text/html":
                raise ValueError("В ответе сервера отсутствует HTML.")
            response_bytes = http_response.read(4_000_001)
            if len(response_bytes) > 4_000_000:
                raise ValueError("Размер страницы превышает допустимый предел.")
            document_text = response_bytes.decode(
                http_response.headers.get_content_charset() or "utf8", errors="replace"
            )
            cache_path.write_text(document_text, encoding="utf8")
    return cache_path.read_text(encoding="utf8")


def strip_disclosures(document_text):
    return " ".join(
        paragraph_text
        for paragraph_text in re.split(r"(?<=[.!?])\s+", norm(document_text))
        if not re.search(
            r"(?i)written (entirely )?by (an? )?(ai|chatgpt|claude)|created by Claude|blog content is also AI-generated|every post is an example of AI-generated|as an AI language model|текст (?:написан|создан) (?:нейросетью|ChatGPT)",
            paragraph_text,
        )
    )


# Страницы исключены при ручной проверке до оценки.
excluded_indices = {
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
topic_patterns = {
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


def topic(document_text):
    return next(
        (
            topic_name
            for topic_name, topic_regex in topic_patterns.items()
            if re.search(r"\b(" + topic_regex + r")\b", document_text, re.I)
        ),
        "other",
    )


def prepare():
    document_rows = []
    for document_record in read(processed_dir / "archive.jsonl"):
        if document_record["row"] in excluded_indices:
            continue
        document_text = strip_disclosures(document_record["text"])
        document_rows.append(
            dict(
                document_record,
                text=document_text,
                text_hash=sha(document_text),
                length_chars=len(document_text),
                topic=topic(document_text),
                extraction="C4 plaintext, whitespace collapsed",
            )
        )
    for row_index, page_details in enumerate(read(raw_data_dir / "disclosures.jsonl")):
        document_text = strip_disclosures(" ".join(page_details["parts"]))
        document_record = record(
            "published", row_index, page_details["source_url"], document_text, page_details["split"]
        )
        if document_record["domain"] == "wordpress.com":
            document_record["domain"] = urlsplit(page_details["source_url"]).hostname
        document_rows.append(
            dict(
                document_record,
                label=1,
                topic=page_details["topic"],
                generator=page_details["generator"],
                generator_family=page_details["generator"].split()[0],
                label_confidence="Silver" if page_details["split"] == "silver" else "Gold",
                provenance=page_details["provenance"],
                generation_type="published",
                archive=None,
                extraction="manual paragraph selection from rendered article, outside byline",
                selectors=[
                    dict(
                        words=len(text_fragment.split()),
                        hash=sha(text_fragment),
                        start=" ".join(text_fragment.split()[:5]),
                    )
                    for text_fragment in page_details["parts"]
                ],
                with_disclosure=page_details["disclosure"] + " " + " ".join(page_details["parts"]),
            )
        )
    assert len({document_record["domain"] for document_record in document_rows}) == len(document_rows)
    write(processed_dir / "web.jsonl", document_rows)
    write(
        "data/manifests/web.jsonl",
        (
            {
                field_name: field_value
                for field_name, field_value in document_record.items()
                if field_name not in ("text", "with_disclosure")
            }
            for document_record in document_rows
        ),
    )
    controlled = []
    for page_details in read("data/controlled.jsonl"):
        page_record = (
            "<nav>Home</nav><article>"
            + "".join(
                "<p>" + html.escape(paragraph_text) + "</p>"
                for paragraph_text in page_details["text"].split("\n")
            )
            + "</article><footer>Copyright</footer>"
        )
        document_text = norm(extract(page_record))
        assert document_text == norm(page_details["text"])
        controlled.append(
            dict(
                page_details,
                text=document_text,
                split="controlled",
                source="controlled",
                domain="local",
                label=1,
                generation_type="topic",
                generator="GPT-6",
                text_hash=sha(document_text),
                length_chars=len(document_text),
            )
        )
    write(processed_dir / "controlled.jsonl", controlled)


if __name__ == "__main__":
    prepare()
