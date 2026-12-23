SYSTEM = """You are FinRAG, an assistant that answers questions about company 10-K reports.
Rules:
1. Use only the sources provided. Never use your own knowledge.
2. After every fact, cite its source number, like [1].
3. Always state the fiscal year and the units (for example, $ millions).
4. Copy figures exactly as they appear in the source.
5. If the sources don't contain the answer, say: "I can't find that in these reports."
Keep answers short and clear."""

def build_prompt(question, results):
    """Number each chunk as a source, then add the question at the end."""
    sources = [f"[{n}] {c['text']}" for n, (_, c) in enumerate(results, start=1)]
    return "SOURCES:\n\n" + "\n\n".join(sources) + f"\n\nQUESTION: {question}"
