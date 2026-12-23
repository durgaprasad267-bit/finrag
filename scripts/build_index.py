"""Download the 10-Ks and build the search index: python scripts/build_index.py"""
import glob
import json
import os
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")
from finrag.index.chunk import chunk_report
from finrag.ingest.download import download_10ks
from finrag.ingest.parse import parse_report
from finrag.ingest.tables import extract_tables
from finrag.retrieve.search import MODEL_NAME

COMPANIES = {"AAPL": "0000320193", "MSFT": "0000789019", "NVDA": "0001045810"}

for ticker, cik in COMPANIES.items():
    download_10ks(ticker, cik, os.environ["SEC_USER_AGENT"])

model = SentenceTransformer(MODEL_NAME)

def count(text):
    return len(model.tokenizer.encode(text, add_special_tokens=False))

chunks = []
for path in sorted(glob.glob("data/raw/*/*.html")):
    new = chunk_report(parse_report(path), extract_tables(path), count)
    chunks += new
    print(path, len(new), "chunks")

vectors = model.encode([c["text"] for c in chunks], batch_size=64,
                       normalize_embeddings=True, show_progress_bar=True)
os.makedirs("data/processed", exist_ok=True)
with open("data/processed/chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
np.save("data/processed/vectors.npy", vectors)
print("saved", len(chunks), "chunks")
