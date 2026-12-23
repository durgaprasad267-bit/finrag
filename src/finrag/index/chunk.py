import re

ITEM_NAMES = {
    "1": "Business", "1A": "Risk Factors", "1C": "Cybersecurity",
    "2": "Properties", "3": "Legal Proceedings",
    "5": "Market for Common Equity", "7": "Management's Discussion (MD&A)",
    "7A": "Market Risk", "8": "Financial Statements",
    "9A": "Controls and Procedures", "15": "Exhibits",
}
MARKER = re.compile(r"\[TABLE (\d+)\]")

def split_long(line, count, limit):
    """Cut a line that is over the limit into sentences, or words if needed."""
    if count(line) <= limit:
        return [line]
    pieces = []
    for sentence in re.split(r"(?<=[.!?;])\s+", line):
        if count(sentence) <= limit:
            pieces.append(sentence)
        else:
            words = sentence.split()
            pieces += [" ".join(words[i:i + 150]) for i in range(0, len(words), 150)]
    return pieces

def pack(lines, count, limit, overlap=0):
    """Fill chunks with whole lines until the next one wouldn't fit."""
    chunks, current, size = [], [], 0
    for line in lines:
        for piece in split_long(line, count, limit):
            n = count(piece)
            if current and size + n > limit:
                chunks.append("\n".join(current))
                last = current[-1]
                keep = count(last) <= overlap and count(last) + n <= limit
                current = [last] if keep else []
                size = count(last) if keep else 0
            current.append(piece)
            size += n
    if current:
        chunks.append("\n".join(current))
    return chunks

def table_chunks(table, count, limit):
    """Turn one table into chunks that each start with its title and units."""
    head = [table["context"]]
    head += [x for x in table["lines"] if x.startswith("Units: ")]
    if table["raw"] > 0:
        head += [x for x in table["lines"] if x.startswith("Columns: ")][:1]
    rows = [x for x in table["lines"] if not x.startswith(("Units: ", "Columns: "))]
    return ["\n".join(head + [body]) for body in pack(rows, count, limit)]

def chunk_report(record, tables, count):
    """Turn one report into a list of chunks with metadata."""
    ticker, year = record["ticker"], record["fiscal_year"]
    sections = record["sections"]
    by_id = {t["table_id"]: t for t in tables}
    chunks = []

    def add(item, kind, body):
        name = ITEM_NAMES.get(item, "")
        if item in ("15", "16") and len(sections["8"]) < 1000:
            name = "Financial Statements"
        header = f"{ticker} 10-K, fiscal year {year}, Item {item} {name}".strip()
        chunks.append({"id": f"{ticker}_{year}_{len(chunks):04d}", "ticker": ticker,
                       "fiscal_year": year, "item": item, "type": kind,
                       "text": header + "\n" + body})

    for item, text in sections.items():
        waiting = []
        for line in text.split("\n"):
            marker = MARKER.fullmatch(line)
            if not marker:
                waiting.append(line)
                continue
            for body in pack(waiting, count, 400, overlap=100):
                add(item, "text", body)
            waiting = []
            for body in table_chunks(by_id[int(marker.group(1))], count, 300):
                add(item, "table", body)
        for body in pack(waiting, count, 400, overlap=100):
            add(item, "text", body)
    return chunks
