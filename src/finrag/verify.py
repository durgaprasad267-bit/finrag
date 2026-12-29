import re

from finrag.retrieve.search import STOPWORDS

CHUNK_ID = re.compile(r"\b[A-Z][A-Z.\-]*_\d{4}_\d+\b")
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December")
DATE = re.compile(rf"\b(?:{MONTHS})\s+\d{{1,2}}\b")
PAGES = re.compile(r"\bpages?\s+\d+(?:\s*(?:-|–|to|and)\s*\d+)?", re.IGNORECASE)   # "page 145" is a place, not a figure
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
    text = PAGES.sub(" ", DATE.sub(" ", CHUNK_ID.sub(" ", answer)))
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
    if number.endswith(",000") and any(n * size == value for n in in_text + sums for size in (1e3, 1e6)):
        return True                         # 909,126,000 is 909,126 (thousand)
    if can_scale and not percent:           # $402.8 billion is 402,836 million
        return any(abs(n / size - value) <= gap
                   for n in in_text + sums if n >= 1000 for size in (1e3, 1e6))
    return False

FIGURE = r"\d[\d,]*(?:\.\d+)?"
YEAR = re.compile(r"\b(?:19|20)\d\d\b")

def invented_inputs(steps):
    """List numbers the model typed into the calculator that no passage or earlier sum had shown it."""
    known, invented = {100, 1000, 1_000_000}, []
    for name, args, output in steps:
        if output.startswith("Error"):
            continue
        if name == "calculator":
            for text in re.findall(FIGURE, args["expression"]):
                number = to_float(text)
                small_count = number == int(number) and number <= 12     # e.g. "/ 3" for an average
                if number not in known and not small_count and text not in invented:
                    invented.append(text)
            known.add(abs(float(output)))
        else:
            known.update(to_float(n) for n in re.findall(FIGURE, output))
    return invented

def years_in(text):
    """Find the years in a text. '2023 to 2025' also means 2024."""
    years = {int(y) for y in YEAR.findall(text)}
    for first, last in re.findall(r"\b((?:19|20)\d\d)\s*(?:to|-|–|through|until)\s*((?:19|20)\d\d)\b", text):
        years.update(range(int(first), int(last) + 1))
    return years

def years_of_figures(chunks):
    """Read rows such as 'Revenue | 2025 = 1,284.6' into {1284.6: {2025}}.
    A figure that also appears without a year is left out, because its year is not certain."""
    years, unsure = {}, set()
    for text in chunks.values():
        for part in re.split(r" \| |\n", text):
            label, equals, value = part.rpartition(" = ")
            numbers = [to_float(n) for n in re.findall(FIGURE, value)]
            if equals and YEAR.search(label) and len(numbers) == 1:
                years.setdefault(numbers[0], set()).update(years_in(label))
            else:
                unsure.update(numbers)
    return {number: found for number, found in years.items() if number not in unsure}

def wrong_years(answer, question, steps):
    """List figures that the passages give for another year, as (figure, its real years, is it certain).
    It is certain when neither the question nor the answer ever names the figure's real year."""
    real = years_of_figures(read_evidence(steps)[0])
    text = CHUNK_ID.sub(" ", answer)
    everywhere = years_in(question) | years_in(text)
    wrong = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text):
        said = years_in(sentence) or everywhere
        for figure, _ in find_figures(sentence):
            found = real.get(to_float(figure))
            if found and said and not found & said:
                wrong.append((figure, sorted(found), not found & everywhere))
    return wrong

# Words in a question that don't say what it is about
FILLER = set("""add adds added all amount average between big biggest change changed combined company compare compared
decrease did document does figure fiscal give grew grow growth high how increase it its large many million more most much
number one over pages paid pay pdf percent percentage quarter report reported rise rose say spend spending spent sum tell
than the their they third fourth first second three total two up value was were what whats year yearly years""".split())

def missing_topic(answer, question, steps):
    """If the cited passages never mention anything the question is about, return those words.
    This catches a lease payment for 2023 that is given as the revenue of 2023."""
    chunks, _ = read_evidence(steps)
    cited = [chunks[c] for c in CHUNK_ID.findall(answer) if c in chunks]
    if not cited or not find_figures(answer):
        return []
    file_name = cited[0].split("\n")[0].lower()
    passages = " ".join(text.partition("\n")[2] for text in cited).lower()
    # Names such as Lyft start with a capital letter, and don't say which figure is meant
    names = {w.lower() for w in re.findall(r"(?<=[a-z,] )[A-Z][A-Za-z]+", question)}
    topic = [w for w in dict.fromkeys(re.findall(r"[a-z]{3,}", question.lower()))
             if w not in FILLER and w not in STOPWORDS and w not in names and w not in file_name]
    return [] if any(w[:5] in passages for w in topic) else topic

def check_pdf_answer(answer, question, steps):
    """The usual check, plus three more for PDFs: invented calculator inputs, wrong years and wrong topic."""
    return {**check_answer(answer, steps),
            "invented_inputs": invented_inputs(steps),
            "wrong_years": wrong_years(answer, question, steps),
            "missing_topic": missing_topic(answer, question, steps)}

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
