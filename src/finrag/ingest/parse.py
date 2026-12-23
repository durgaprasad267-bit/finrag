import os
import re
import warnings
from finrag.ingest.tables import get_rows, table_to_lines
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BLOCKS = ["p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"]

ITEM_PATTERN = re.compile(
    r"^item\s+(1a|1b|1c|1|2|3|4|5|6|7a|7|8|9a|9b|9c|9|10|11|12|13|14|15|16)\s*\.",
    re.IGNORECASE | re.MULTILINE,
)
FOOTER = re.compile(r"^.+ \| \d{4} Form 10-K \| \d+\n?", re.MULTILINE)
PAGE_HEADER = re.compile(
    r"^(?:\d{1,3}\n)?(?:PART [IV]+(?:\s+Item \d+[ABC]?)?|Table of Contents)(?:\n|\Z)",
    re.MULTILINE,
)
BULLET = re.compile(r"^•\n", re.MULTILINE)

def html_to_text(path):
    """Read a 10-K HTML file and return its visible text."""
    with open(path, encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "lxml")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    for i, table in enumerate(soup.find_all("table")):
        _, labelled, raw = table_to_lines(get_rows(table))
        if labelled + raw > 0:
            table.replace_with(f"\n[TABLE {i}]\n")
    for tag in soup(["br"]):
        tag.replace_with("\n")
    for tag in soup(["td", "th"]):
        tag.append(" ")
    for tag in soup(BLOCKS):
        gap = " " if tag.find_parent(["td", "th"]) else "\n"
        tag.insert_before(gap)
        tag.append(gap)
    text = soup.get_text()
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)

def clean_text(text):
    """Remove page headers and footers, and rejoin bullets."""
    text = FOOTER.sub("", text)
    text = PAGE_HEADER.sub("", text)
    text = BULLET.sub("• ", text)
    return text

def split_sections(text):
    """Cut the text into sections, like {"1A": "..."}."""
    last = {}
    for m in ITEM_PATTERN.finditer(text):
        last[m.group(1).upper()] = m.start()
    starts = sorted(last.items(), key=lambda pair: pair[1])
    sections = {}
    for i, (item, start) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(text)
        sections[item] = text[start:end]
    return sections

def parse_report(path):
    """Turn data/raw/AAPL/AAPL_2026.html into one record with metadata."""
    name = os.path.basename(path).replace(".html", "")
    ticker, year = name.split("_")
    sections = split_sections(clean_text(html_to_text(path)))
    return {"ticker": ticker, "fiscal_year": int(year), "sections": sections}
