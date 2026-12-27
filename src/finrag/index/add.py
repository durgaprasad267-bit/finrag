import glob
import json

import numpy as np
from finrag.index.chunk import chunk_report
from finrag.ingest.download import download_10ks
from finrag.ingest.parse import parse_report
from finrag.ingest.tables import extract_tables

CHUNKS = "data/processed/chunks.jsonl"
VECTORS = "data/processed/vectors.npy"

def add_company(company, model, user_agent):
    """Download, chunk and embed one company, and add it to the index. Returns chunks added."""
    ticker = company["ticker"]
    with open(CHUNKS, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    if any(c["ticker"] == ticker for c in chunks):
        print(ticker, "is already in the index")
        return 0

    download_10ks(ticker, company["cik"], user_agent)
    paths = sorted(glob.glob(f"data/raw/{ticker}/*.html"))
    if not paths:
        raise ValueError(f"No 10-K reports found for {company['name']}")

    def count(text):
        return len(model.tokenizer.encode(text, add_special_tokens=False))

    new = []
    for path in paths:
        new += chunk_report(parse_report(path), extract_tables(path), count)
    new_vectors = model.encode([c["text"] for c in new], batch_size=64,
                               normalize_embeddings=True, show_progress_bar=True)

    vectors = np.vstack([np.load(VECTORS), new_vectors])
    np.save(VECTORS, vectors)
    with open(CHUNKS, "w", encoding="utf-8") as f:
        for c in chunks + new:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return len(new)
