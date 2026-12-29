import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "
STOPWORDS = set("""a an and are as at be been by can could did do does for from had
has have how i in is it its me of on or our should tell that the their them there
these they this to was we were what when where which who why will with would you
your""".split())

def words(text):
    """Split text into lowercase words, without the common filler words."""
    found = re.findall(r"[a-z0-9]+(?:[.,]\d+)*", text.lower())
    return [w for w in found if w not in STOPWORDS]

def find_model(name):
    """Use the copy in our models folder if there is one, or else the name, which downloads it."""
    folder = Path("models") / name.split("/")[1]
    return str(folder) if folder.exists() else name

def load_index(folder="data/processed", model=None):
    """Load the chunks, vectors and keyword index. Pass a loaded embedding model to use it again."""
    with open(f"{folder}/chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    vectors = np.load(f"{folder}/vectors.npy")
    assert len(chunks) == len(vectors), "chunks and vectors don't match"
    return {"chunks": chunks, "vectors": vectors,
            "bm25": BM25Okapi([words(c["text"]) for c in chunks]),
            "model": model or SentenceTransformer(find_model(MODEL_NAME))}

def top_matches(index, scores, k, filters):
    """Return the k best (score, chunk) pairs that match the filters."""
    chunks = index["chunks"]
    keep = np.array([all(c[key] == value for key, value in filters.items())
                     for c in chunks])
    scores = np.where(keep, scores, 0)
    best = np.argsort(-scores)[:k]
    return [(float(scores[i]), chunks[i]) for i in best if scores[i] > 0]

def meaning_search(index, question, k=3, **filters):
    q = index["model"].encode(PREFIX + question, normalize_embeddings=True)
    return top_matches(index, index["vectors"] @ q, k, filters)

def keyword_search(index, question, k=3, **filters):
    return top_matches(index, index["bm25"].get_scores(words(question)), k, filters)

def search(index, question, k=5, **filters):
    """Hybrid search: combine both rankings with Reciprocal Rank Fusion."""
    points, by_id = {}, {}
    for method in (meaning_search, keyword_search):
        for rank, (_, c) in enumerate(method(index, question, 20, **filters), start=1):
            points[c["id"]] = points.get(c["id"], 0) + 1 / (60 + rank)
            by_id[c["id"]] = c
    best = sorted(points, key=points.get, reverse=True)[:k]
    return [(points[i], by_id[i]) for i in best]
