import re

CHUNK_ID = re.compile(r"\b[A-Z][A-Z.\-]*_\d{4}_\d+\b")
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December")
DATE = re.compile(rf"\b(?:{MONTHS})\s+\d{{1,2}}\b")
# A number that isn't part of a word such as FY2025 or 10-K, then an optional % sign
NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\d]|-?[A-Za-z])(\)?\s?(?:%|percent))?")

def to_float(text):
    """Turn '402,836' into 402836.0."""
    return float(text.replace(",", ""))

def read_evidence(steps):
    """Collect what the agent saw: the text of each chunk, and the calculator's results."""
    chunks, sums = {}, []
    for name, _, output in steps:
        if output.startswith("Error"):
            continue
        if name == "calculator":
            sums.append(abs(float(output)))
        else:
            for part in re.split(r"\n\n(?=\[[A-Z])", output):
                found = re.match(r"\[([^\]]+)\] ", part)
                if found:
                    chunks[found.group(1)] = part[found.end():]
    return chunks, sums

def find_figures(answer):
    """List the figures worth checking, as (text, is_percent). Skips IDs, dates, years and small counts."""
    text = DATE.sub(" ", CHUNK_ID.sub(" ", answer))
    figures = []
    for match in NUMBER.finditer(text):
        number, percent = match.group(1).rstrip(","), bool(match.group(2))
        has_dollar = text[:match.start()].endswith("$")
        plain = number.isdigit() and not percent and not has_dollar
        if plain and (int(number) <= 100 or 1990 <= int(number) <= 2040):
            continue
        if (number, percent) not in figures:
            figures.append((number, percent))
    return figures

def is_supported(number, percent, in_text, sums, can_scale):
    """Is this figure in the cited chunks, or a rounded calculator result?"""
    value = to_float(number)
    decimals = len(number.split(".")[1]) if "." in number else 0
    gap = 0.5 * 10 ** -decimals + 1e-6      # how far rounding can move a number
    if value in in_text:
        return True
    if any(abs(s - value) <= gap or (percent and abs(s * 100 - value) <= gap) for s in sums):
        return True
    if can_scale and not percent:           # $402.8 billion is 402,836 million
        return any(abs(n / size - value) <= gap
                   for n in in_text + sums if n >= 1000 for size in (1e3, 1e6))
    return False

def check_answer(answer, steps):
    """Check that every citation was retrieved and every figure can be traced to the evidence."""
    chunks, sums = read_evidence(steps)
    cited = list(dict.fromkeys(CHUNK_ID.findall(answer)))
    in_text = [to_float(n) for c in cited if c in chunks
               for n in re.findall(r"\d[\d,]*(?:\.\d+)?", chunks[c])]
    can_scale = bool(re.search(r"million|billion|trillion", answer, re.IGNORECASE))
    figures = find_figures(answer)
    return {
        "citations": len(cited),
        "figures": len(figures),
        "bad_citations": [c for c in cited if c not in chunks],
        "untraced_figures": [n + ("%" if p else "") for n, p in figures
                             if not is_supported(n, p, in_text, sums, can_scale)],
    }
