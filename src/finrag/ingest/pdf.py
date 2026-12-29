import re
import threading

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

pdf_lock = threading.Lock()  # pdfium can only do one thing at a time
ocr = {}                     # keeps the OCR model after its first use
DPI = 200                    # how sharp the picture of a scanned page is

def join_rows(boxes):
    """Put pieces of text that sit side by side on one line: 'Net sales | 391,035'."""
    lines, row = [], []
    for box in boxes + [None]:
        if row and box:
            left, top, right, bottom, _ = row[-1]
            overlap = min(bottom, box[3]) - max(top, box[1])
            same_line = overlap > 0.5 * min(bottom - top, box[3] - box[1]) and box[0] >= left
            if same_line:
                row.append(box)
                continue
        if row:
            line = row[0][4]
            for before, piece in zip(row, row[1:]):
                height = piece[3] - piece[1]
                gap = piece[0] - before[2]
                if piece[4] in (")", "%", ")%"):
                    line += piece[4]
                elif gap > 1.2 * height and before[4] not in ("$", "("):
                    line += " | " + piece[4]
                else:
                    line += ("" if gap < 0.15 * height else " ") + piece[4]
            lines.append(re.sub(r"\s+", " ", line).strip())
        row = [box]
    return [line for line in lines if line]

YEAR = re.compile(r"\b(?:19|20)\d\d\b")
FIGURE = re.compile(r"[(+\-–—]*\d[\d,.]*[)%]*|[-–—]")

def label_columns(lines):
    """Write the year next to each figure: 'Revenue | 2025 = 1,284.6 | 2024 = 1,172.3'.
    A row is only labelled when it has exactly one figure for each year in the heading."""
    done, years = [], []
    for line in lines:
        cells = line.split(" | ")
        heading = [c for c in cells if YEAR.search(c) and len(c.split()) <= 4]
        if len(heading) >= 2 and len(heading) >= len(cells) - 1 and cells[-len(heading):] == heading:
            years = heading
            done.append("Columns: " + line)
            continue
        rest = " ".join(cells[1:])
        sign = next((x for x in "$£€¥" if x in rest), "")
        rest = re.sub(r"[$£€¥§]|\bS\b", " ", rest)     # OCR sometimes reads $ as S or §
        figures = rest.split()
        if years and len(figures) == len(years) and all(FIGURE.fullmatch(f) for f in figures):
            line = " | ".join([cells[0]] + [f"{y} = {sign}{f}" for y, f in zip(years, figures)])
        elif len(cells) == 1 and len(line.split()) > 12:
            years = []                   # a sentence, so the table has ended
        done.append(line)
    return done

def text_boxes(page):
    """Read the text that is stored inside the PDF, with the position of each piece."""
    text = page.get_textpage()
    height = page.get_height()
    boxes = []
    for i in range(text.count_rects()):
        left, bottom, right, top = text.get_rect(i)
        piece = text.get_text_bounded(left, bottom, right, top).strip()
        if piece:
            boxes.append((left, height - top, right, height - bottom, piece))
    return boxes

def needs_ocr(page, text):
    """Is this page a picture? Then it has almost no text, or text that can't be read."""
    letters = sum(c.isalnum() for c in text)
    strange = sum(c == "\ufffd" or "\ue000" <= c <= "\uf8ff" for c in text)
    if strange > 0.2 * max(len(text), 1):
        return True
    has_picture = any(True for _ in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]))
    return letters < 100 and (has_picture or letters == 0)

def in_reading_order(boxes, width):
    """Sort OCR pieces from top to bottom. On a two-column page, read the left column first."""
    middle = width / 2
    left = [b for b in boxes if b[2] <= middle * 1.03]
    right = [b for b in boxes if b[0] >= middle * 0.97]
    def words(side):
        return np.median([len(b[4].split()) for b in side]) if side else 0
    crossing = len(boxes) - len(left) - len(right)
    two_columns = min(len(left), len(right)) >= 8 and min(words(left), words(right)) >= 4 and crossing <= 0.15 * len(boxes)
    if two_columns:
        first = min(b[1] for b in left + right)
        wide = [b for b in boxes if b not in left and b not in right]
        groups = [[b for b in wide if b[1] < first], left, right, [b for b in wide if b[1] >= first]]
    else:
        groups = [boxes]
    ordered = []
    for group in groups:
        rest = sorted(group, key=lambda b: (b[1] + b[3]) / 2)
        while rest:                      # take one row at a time, then sort it left to right
            top = rest[0]
            row = [b for b in rest if (b[1] + b[3]) / 2 < top[3]]
            ordered += sorted(row, key=lambda b: b[0])
            rest = [b for b in rest if b not in row]
    return ordered

def ocr_boxes(picture):
    """Read the text in a picture with a small OCR model that runs on this computer."""
    if "engine" not in ocr:
        from rapidocr import RapidOCR
        ocr["engine"] = RapidOCR(params={"Global.log_level": "error"})
    result = ocr["engine"](picture)
    if result.txts is None:
        return []
    boxes = []
    for corners, piece in zip(result.boxes, result.txts):
        (left, top), (right, bottom) = corners.min(axis=0), corners.max(axis=0)
        boxes.append((float(left), float(top), float(right), float(bottom), piece))
    return in_reading_order(boxes, picture.shape[1])

def page_picture(page, dpi=DPI):
    """Draw one page as a picture. Very large pages are drawn less sharply, to save memory."""
    longest = max(page.get_size())
    return page.render(scale=min(dpi / 72, 3500 / longest)).to_numpy()

def read_pdf(path):
    """Read a PDF one page at a time. Yields (page number, total pages, lines, was it OCR)."""
    with pdf_lock:
        pdf = pdfium.PdfDocument(path)
        total = len(pdf)
    try:
        for i in range(total):
            with pdf_lock:
                page = pdf[i]
                boxes = text_boxes(page)
                scanned = needs_ocr(page, "".join(b[4] for b in boxes))
                picture = page_picture(page) if scanned else None
                page.close()
            if scanned:
                boxes = ocr_boxes(picture) or boxes
            yield i + 1, total, label_columns(join_rows(boxes)), scanned
    finally:
        ocr.clear()                      # give the OCR model's memory back before the next step
        with pdf_lock:
            pdf.close()
