"""Read one scanned page with OCR, to check that the PDF reader works on this computer."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from finrag.ingest.pdf import read_pdf

start = time.time()
for number, total, lines, scanned in read_pdf(ROOT / "samples" / "harbour-scanned.pdf"):
    if number == 2:
        print(f"Page {number} of {total}, read with {'OCR' if scanned else 'the text inside the PDF'}:\n")
        print("\n".join(lines))
print(f"\n✅ All {total} pages read in {time.time() - start:.1f} seconds")
