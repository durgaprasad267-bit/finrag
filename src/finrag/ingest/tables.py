import re
import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

YEAR = re.compile(r"\b20\d\d\b")
VALUE = re.compile(r"\(?[\d,.]+\)?\s?%?\)?|—")

def get_rows(table):
    """Return the table as a list of rows, each a list of cell texts."""
    return [[c.get_text(" ", strip=True) for c in r.find_all(["td", "th"])]
            for r in table.find_all("tr")]

def clean_row(cells):
    """Drop spacer cells and $ signs, and rejoin ) and % to their number."""
    out = []
    for cell in cells:
        cell = cell.replace("\xa0", " ").lstrip("$ ")
        cell = cell.replace("( ", "(").replace(" )", ")")
        if cell == "":
            continue
        if cell in (")", "%", ")%", ") %") and out:
            out[-1] += cell
        else:
            out.append(cell)
    return out

def is_value(cell):
    """True for 416,161 or (321) or 12% or —, but not for a year like 2026."""
    return bool(VALUE.fullmatch(cell)) and not YEAR.fullmatch(cell)

def is_junk(rows):
    """True for contents pages and exhibit lists."""
    text = " ".join(cell for row in rows[:4] for cell in row)
    return text.startswith("Page") or "Exhibit Description" in text

def table_to_lines(rows):
    """Return (lines, labelled, raw). Every row with numbers becomes a line."""
    rows = [clean_row(r) for r in rows]
    if is_junk([r for r in rows if r]):
        return [], 0, 0
    columns, period, group, used, colon = [], "", "", False, False
    lines, labelled, raw = [], 0, 0
    for row in rows:
        if not row:
            if used and colon:
                group = ""
        elif any(is_value(c) for c in row[1:]):
            if is_value(row[0]):
                label, values = "(no label)", row
            else:
                label, values = row[0], row[1:]
            if label.startswith("Total"):
                group = ""
            used = True
            name = " / ".join(p for p in (period, group, label) if p)
            if len(values) == len(columns):
                values = [f"{c} = {v}" for c, v in zip(columns, values)]
                labelled += 1
            else:
                raw += 1
            lines.append(name + " | " + " | ".join(values))
        elif len(row) == 1:
            if row[0].startswith("("):
                lines.append("Units: " + row[0])
            elif YEAR.search(row[0]) and len(row[0]) < 40:
                period, group = row[0], ""
            else:
                group, used, colon = row[0].rstrip(":"), False, row[0].endswith(":")
        else:
            if row[0].startswith("("):
                lines.append("Units: " + row[0])
                row = row[1:]
            elif row[0].endswith(","):
                row = row[1:]
            columns, group = row, ""
            if YEAR.search(" ".join(row)):
                period = ""
            lines.append("Columns: " + " | ".join(row))
    return lines, labelled, raw

def text_before(table, size=250):
    """Return the text just above a table: usually its title and units."""
    pieces = table.find_all_previous(string=True, limit=20)
    text = " ".join(" ".join(reversed(pieces)).split())
    return text[-size:]

def extract_tables(path):
    """Return every data table in a report as a dict."""
    with open(path, encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "lxml")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    tables = []
    for i, table in enumerate(soup.find_all("table")):
        lines, labelled, raw = table_to_lines(get_rows(table))
        if labelled + raw > 0:
            tables.append({"table_id": i, "context": text_before(table),
                           "lines": lines, "labelled": labelled, "raw": raw})
    return tables
