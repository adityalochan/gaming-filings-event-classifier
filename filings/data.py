"""Download 8-K press releases from SEC EDGAR and build the labelled dataset.

Run from the repo root:
    python -m filings.data

Steps:
1. get the list of filings for each company
2. keep the 8-Ks whose Item code is in our label map
3. download the press release (EX-99) of each filing
4. clean the text
5. remove duplicates, save the csv and the fingerprint

Everything that is downloaded is saved in data/raw/, so the second run does not
need the internet.
"""

import csv
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from html.parser import HTMLParser

from filings.config import load_config, resolve

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{acc}-index.htm"
SEC_BASE = "https://www.sec.gov"

COLUMNS = [
    "cik",
    "company",
    "filing_date",
    "accession",
    "items",
    "label",
    "n_chars",
    "text",
]


class SecClient:
    # sends the User-Agent the SEC asks for, waits between requests and saves
    # every download on disk

    def __init__(self, user_agent, requests_per_second, cache_dir):
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC_USER_AGENT is missing in .env, "
                "it must look like 'Name email@example.com'"
            )
        self.user_agent = user_agent
        self.min_interval = 1.0 / requests_per_second
        self.cache_dir = cache_dir
        self.last_request = 0.0

    def get(self, url, cache_name):
        path = self.cache_dir / cache_name
        if path.exists():
            return path.read_bytes()

        # try up to 4 times, waiting longer after each error
        for attempt in range(4):
            wait = self.min_interval - (time.monotonic() - self.last_request)
            if wait > 0:
                time.sleep(wait)
            self.last_request = time.monotonic()

            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = resp.read()
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 3:
                    time.sleep(2**attempt * 2)
                    continue
                raise
            except urllib.error.URLError:
                if attempt < 3:
                    time.sleep(2**attempt * 2)
                    continue
                raise

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return body


class IndexParser(HTMLParser):
    # reads the table of a filing index page and saves (type, link) for each row
    # columns of the table: Seq, Description, Document, Type, Size

    def __init__(self):
        super().__init__()
        self.rows = []
        self.cells = []
        self.href = ""
        self.in_td = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells = []
            self.href = ""
        elif tag == "td":
            self.in_td = True
            self.cells.append("")
        elif tag == "a" and self.in_td and not self.href:
            self.href = dict(attrs).get("href", "")

    def handle_endtag(self, tag):
        if tag == "td":
            self.in_td = False
        elif tag == "tr" and len(self.cells) >= 4 and self.href:
            self.rows.append((self.cells[3].strip(), self.href))

    def handle_data(self, data):
        if self.in_td and self.cells:
            self.cells[-1] += data


def find_press_release(index_html):
    # link of the first EX-99 document (the press release), None if there is none
    parser = IndexParser()
    parser.feed(index_html)
    for doc_type, href in parser.rows:
        if doc_type.upper().startswith("EX-99") and href.lower().endswith(
            (".htm", ".html", ".txt")
        ):
            # some links go through the inline XBRL viewer, we only want the real path
            return href.split("/ix?doc=")[-1]
    return None


def label_from_items(items, label_map):
    # the first one that is in the map gives the label
    for item in items.split(","):
        item = item.strip()
        if item in label_map:
            return label_map[item]
    return None


class TextExtractor(HTMLParser):
    # turns html into plain text, new line for the block tags
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "table"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


EMAIL_RE = re.compile(r"\S+@\S+\.\w+")
URL_RE = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
ITEM_RE = re.compile(r"\bItem\s+\d{1,2}\.\d{2}\b", re.IGNORECASE)
CONTACT_RE = re.compile(
    r"\b(Investor|Media|Press)(\s+Relations)?\s+Contacts?:?\s+([A-Z][\w.'-]+\s+){1,3}",
)
BOILERPLATE_RE = re.compile(
    r"\b(EX-99\.\d+|FOR IMMEDIATE RELEASE|Exhibit\s+99\.\d+)\b", re.IGNORECASE
)


def clean_text(raw_html, max_chars):
    # html to plain text, then remove contact details and the "Item x.xx" text
    # (the Item code is the label, so it must not stay in the text)
    extractor = TextExtractor()
    extractor.feed(raw_html)
    text = html.unescape("".join(extractor.parts)).replace("\xa0", " ")

    text = CONTACT_RE.sub(" ", text)
    for pattern in (EMAIL_RE, URL_RE, PHONE_RE, ITEM_RE, BOILERPLATE_RE):
        text = pattern.sub(" ", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def collect(cfg, client):
    data_cfg = cfg["data"]
    label_map = {str(k): v for k, v in data_cfg["label_map"].items()}
    rows = []

    for company, cik in data_cfg["companies"].items():
        subs = json.loads(
            client.get(SUBMISSIONS_URL.format(cik=cik), f"{cik}/submissions.json")
        )
        recent = subs["filings"]["recent"]
        kept = 0

        for form, date, acc, items in zip(
            recent["form"],
            recent["filingDate"],
            recent["accessionNumber"],
            recent["items"],
            strict=True,
        ):
            if form != data_cfg["form_type"]:
                continue
            label = label_from_items(items, label_map)
            if label is None:
                continue

            acc_nodash = acc.replace("-", "")
            index_url = INDEX_URL.format(cik=cik, acc_nodash=acc_nodash, acc=acc)
            try:
                index_html = client.get(index_url, f"{cik}/{acc}-index.htm").decode(
                    "utf-8", "replace"
                )
                href = find_press_release(index_html)
                if href is None:
                    continue  # this 8-K has no press release
                raw = client.get(SEC_BASE + href, f"{cik}/{acc}-ex99.htm").decode(
                    "utf-8", "replace"
                )
            except urllib.error.HTTPError as e:
                print(f"  skip {company} {acc}: HTTP {e.code}", file=sys.stderr)
                continue

            text = clean_text(raw, data_cfg["max_chars"])
            if len(text) < data_cfg["min_chars"]:
                continue

            rows.append(
                {
                    "cik": cik,
                    "company": company,
                    "filing_date": date,
                    "accession": acc,
                    "items": items,
                    "label": label,
                    "n_chars": len(text),
                    "text": text,
                }
            )
            kept += 1

        print(f"{company:<25} {kept:4d} press releases")
    return rows


def deduplicate(rows):
    # same text twice -> keep only the oldest filing
    seen = set()
    result = []
    for row in sorted(rows, key=lambda r: (r["filing_date"], r["accession"])):
        key = hashlib.sha256(row["text"].lower().encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def write_outputs(rows, cfg):
    csv_path = resolve(cfg["paths"]["processed_csv"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    fingerprint = {
        "file": cfg["paths"]["processed_csv"],
        "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "rows": len(rows),
        "labels": dict(Counter(r["label"] for r in rows).most_common()),
        "companies": dict(Counter(r["company"] for r in rows).most_common()),
        "date_range": [rows[0]["filing_date"], rows[-1]["filing_date"]]
        if rows
        else None,
    }
    fp_path = resolve(cfg["paths"]["fingerprint"])
    fp_path.parent.mkdir(parents=True, exist_ok=True)
    fp_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    return fingerprint


def main():
    cfg = load_config()
    client = SecClient(
        user_agent=os.environ.get("SEC_USER_AGENT", ""),
        requests_per_second=cfg["data"]["requests_per_second"],
        cache_dir=resolve(cfg["paths"]["raw_dir"]),
    )
    rows = deduplicate(collect(cfg, client))
    fp = write_outputs(rows, cfg)

    print(f"\nRows: {fp['rows']}  Labels: {fp['labels']}")
    print(f"Dates: {fp['date_range']}  SHA-256: {fp['sha256'][:16]}...")
    print(f"Wrote {cfg['paths']['processed_csv']} and {cfg['paths']['fingerprint']}")


if __name__ == "__main__":
    main()
