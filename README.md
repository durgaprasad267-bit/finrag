# FinRAG

An agentic RAG system that answers questions about Apple, Microsoft and NVIDIA 10-K reports
(fiscal years 2024 to 2026) and cites its sources.

## How it works

1. **Ingest:** downloads 10-Ks from SEC EDGAR, splits them into the 23 standard Items, and rebuilds
   tables so numbers keep their label, period and column.
2. **Index:** makes token-sized chunks with company and year metadata, embedded with bge-small-en-v1.5.
3. **Retrieve:** hybrid search (embeddings + BM25, joined with Reciprocal Rank Fusion) plus a cross-encoder re-ranker.
4. **Agent:** Claude chooses the company and year, searches as often as it needs, uses a calculator, and cites its sources.

## Results

| Version | Score |
|---|---|
| Basic RAG | 9 of 12 |
| Hybrid and re-ranked results combined | 10 of 12 |
| Agent, on a larger and harder exam | 19 of 20 |

Scoring checks that the expected text appears in the answer. The one miss was a correct figure
written in rounded form.

## Run it

    pip install -r requirements.txt
    export SEC_USER_AGENT="Your Name your@email.com"
    export ANTHROPIC_API_KEY="..."
    python scripts/build_index.py
    python scripts/ask.py "Compare the revenue growth of Apple, Microsoft and NVIDIA in fiscal 2026."

## Known limits

- Reads 10-K reports in HTML from SEC EDGAR only. PDFs are not supported yet.
- Table groups shown only by indentation can lose their heading.
- About a quarter of table rows are kept without column labels, because the columns don't line up.
- The exam is small and checks figures, not the quality of longer analysis.

This is a learning project, not investment advice.
