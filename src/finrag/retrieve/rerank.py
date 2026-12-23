from sentence_transformers import CrossEncoder
from finrag.retrieve.search import search

def load_reranker():
    return CrossEncoder("BAAI/bge-reranker-base", max_length=512)

def retrieve(index, reranker, question, k=5, **filters):
    """Return the top k re-ranked chunks plus the top k hybrid chunks."""
    hybrid = [c for _, c in search(index, question, k=20, **filters)]
    if not hybrid:
        return []
    scores = reranker.predict([(question, c["text"]) for c in hybrid])
    score_of = {c["id"]: float(s) for c, s in zip(hybrid, scores)}
    reranked = sorted(hybrid, key=lambda c: score_of[c["id"]], reverse=True)
    chosen = {c["id"]: c for c in reranked[:k] + hybrid[:k]}
    return [(score_of[i], c) for i, c in chosen.items()]
