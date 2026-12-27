# FinRAG

An agentic RAG system that answers questions about company 10-K reports and cites its sources.
Tested on Apple, Microsoft and NVIDIA (fiscal years 2024 to 2026) and Tesla (2023 to 2025).
Other companies that file 10-Ks with the SEC can be added by name.

## How it works

1. **Ingest:** downloads 10-Ks from SEC EDGAR, splits them into the 23 standard Items, and rebuilds
   tables so numbers keep their label, period and column.
2. **Index:** makes token-sized chunks with company and year metadata, embedded with bge-small-en-v1.5.
3. **Retrieve:** hybrid search (embeddings + BM25, joined with Reciprocal Rank Fusion) plus a cross-encoder re-ranker.
4. **Agent:** Claude chooses the company and year, searches as often as it needs, uses a calculator, and cites its sources.
5. **Add a company:** looks up the name in the SEC's company list, then embeds only the new reports.

## Results

| Version | Score |
|---|---|
| Basic RAG | 9 of 12 |
| Hybrid and re-ranked results combined | 10 of 12 |
| Agent, on a larger and harder exam | 19 of 20 |
| Agent, after adding Tesla (two runs) | 21 and 22 of 22 |
| Agent, with multi-hop and trick questions added (one run) | 30 of 30 |

Scoring checks that the expected text appears in the answer. Both agent misses were correct figures
written in another form, such as "$3,620 million" instead of "$3.6 billion". Answers vary a little
between runs, so scores can too.

## Fact checking

Plain Python checks every answer, with no extra LLM call. Each cited chunk must have been retrieved,
and each figure must appear in a cited chunk or a calculator result. The web page shows a tick or a warning.
This proves that a figure is in the evidence, not that it is the right figure for the question.

The exam has 30 questions in three groups: lookup (17), multi-hop (7) and hallucination (6), which covers
missing data and false claims. All 30 answers passed this check too. The exam is small and self-written,
so a full score means it needs harder questions, not that the system is always right.

## Run it

    pip install -r requirements.txt
    export SEC_USER_AGENT="Your Name your@email.com"
    export ANTHROPIC_API_KEY="..."
    python scripts/build_index.py
    python scripts/ask.py "Compare the revenue growth of Apple, Microsoft and NVIDIA in fiscal 2026."

## Web app

Build the index first, then start the server and open http://localhost:8000:

    uvicorn finrag.api.app:app --app-dir src

Ask questions on the page, or type a company name to fetch and add its 10-K reports.

## Add a company from Python

Build the index first. Then run this in Python from the project folder, with `src` on your PYTHONPATH:

    import os
    from sentence_transformers import SentenceTransformer
    from finrag.index.add import add_company
    from finrag.ingest.companies import find_company, load_companies
    from finrag.retrieve.search import MODEL_NAME

    user_agent = os.environ["SEC_USER_AGENT"]
    matches = find_company("Tesla", load_companies(user_agent))
    print(matches)  # check that the first match is the company you want
    add_company(matches[0], SentenceTransformer(MODEL_NAME), user_agent)

## Known limits

- Reads 10-K reports in HTML from SEC EDGAR only. PDFs are not supported yet.
- Table groups shown only by indentation can lose their heading.
- About a quarter of table rows are kept without column labels, because the columns don't line up.
- The exam is small and checks figures, not the quality of longer analysis.

This is a learning project, not investment advice.
