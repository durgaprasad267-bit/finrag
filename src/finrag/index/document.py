import re

from rank_bm25 import BM25Okapi

from finrag.index.chunk import pack
from finrag.ingest.pdf import read_pdf
from finrag.retrieve.search import words

# "in millions" or "£m", but not "$350 million", which is just a figure
UNITS = re.compile(r"(?:\bin|[£$€])\s*[£$€]?\s*(?:thousands|millions|billions)\b|'000|(?:^|\s)[£$€]\s?(?:m|bn|k)\b", re.IGNORECASE)

def is_row(line):
    return " | " in line and not line.startswith("Columns: ")

def split_tables(lines):
    """Group a page's lines into (is it a table, lines), so that a table keeps its own heading."""
    def is_prose(line):
        return " | " not in line and (len(line.split()) > 12 or (line.endswith(".") and len(line.split()) > 4))
    blocks = []
    for line in lines:
        prose = is_prose(line)
        if not blocks or blocks[-1][0] != prose:
            blocks.append((prose, []))
        blocks[-1][1].append(line)
    groups = []
    for _, block in blocks:
        table = sum(is_row(line) for line in block) >= 2
        if groups and not table and not groups[-1][0]:
            groups[-1][1].extend(block)      # ordinary text joins the text before it
        else:
            groups.append((table, list(block)))
    return groups

def table_bodies(lines, count, limit):
    """Cut a long table into parts, and repeat its heading on top of each part."""
    first = next(i for i, line in enumerate(lines) if is_row(line))
    head = lines[max(0, first - 6):first]
    parts = pack(lines[first:], count, max(limit - count("\n".join(head)), 150))
    return ["\n".join((lines[:first] if i == 0 else head) + [part]) for i, part in enumerate(parts)]

def chunk_page(name, number, lines, count):
    """Cut one page into chunks. A chunk never crosses a page, so its ID gives the exact page."""
    title = lines[0] if len(lines[0].split()) <= 12 else None
    units = next((x for x in lines if UNITS.search(x) and len(x.split()) <= 20 and " | " not in x), None)
    bodies = []
    for table, group in split_tables(lines):
        bodies += table_bodies(group, count, 350) if table else pack(group, count, 350, overlap=80)
    chunks = []
    for body in bodies:
        reminder = [x for x in dict.fromkeys([title, units]) if x and x not in body]
        if reminder:                         # a later chunk still needs the page's title and units
            body = "Page heading: " + " / ".join(reminder) + "\n" + body
        chunks.append({"id": f"PAGE_{number:04d}_{len(chunks) + 1:04d}", "page": number,
                       "text": f"{name}, page {number}\n{body}"})
    return chunks

def index_pdf(path, name, model, on_page=lambda number, total, scanned: None):
    """Read, chunk and embed one PDF. The index stays in memory: nothing is written to disk."""
    def count(text):
        return len(model.tokenizer.encode(text, add_special_tokens=False))

    chunks = []
    for number, total, lines, scanned in read_pdf(path):
        if lines:
            chunks += chunk_page(name, number, lines, count)
        on_page(number, total, scanned)  # tells the web page how far we are
    if not chunks:
        raise ValueError("No text was found in this PDF.")
    vectors = model.encode([c["text"] for c in chunks], batch_size=32, normalize_embeddings=True)
    return {"chunks": chunks, "vectors": vectors, "model": model,
            "bm25": BM25Okapi([words(c["text"]) for c in chunks])}
