from sentence_transformers import CrossEncoder
from finrag.retrieve.search import find_model, search

RERANKER_NAME = "BAAI/bge-reranker-base"

def load_reranker(half=False):
    """Load the re-ranker. half=True keeps its numbers in 16 bits, which halves its memory."""
    size = {"dtype": "float16"} if half else {}
    return CrossEncoder(find_model(RERANKER_NAME), max_length=512, model_kwargs=size)

def retrieve(index, reranker, question, k=5, **filters):
    """Return the top k re-ranked chunks plus the top k hybrid chunks."""
    hybrid = [c for _, c in search(index, question, k=20, **filters)]
    if not hybrid:
        return []
    scores = reranker.predict([(question, c["text"]) for c in hybrid], batch_size=8)
    score_of = {c["id"]: float(s) for c, s in zip(hybrid, scores)}
    reranked = sorted(hybrid, key=lambda c: score_of[c["id"]], reverse=True)
    chosen = {c["id"]: c for c in reranked[:k] + hybrid[:k]}
    return [(score_of[i], c) for i, c in chosen.items()]
