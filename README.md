# FinRAG

An agentic RAG system that answers questions about company 10-K reports, or your own PDF, and cites its sources.
It runs on Claude, or fully offline on an 8 GB MacBook Air with a small model I fine-tuned.
Type a company name to add its reports, ask a question, and click any citation to read the passage behind it.

![FinRAG answering a question about Apple, with the cited cash flow statement open beside the answer](docs/screenshot.png)

The exam below covers Apple, Microsoft, NVIDIA, Tesla and Alphabet. Other companies that file 10-Ks
with the SEC can be added by name.

## How it works

```mermaid
flowchart LR
    Q[Question] --> A[Agent: Claude or<br>the fine-tuned model]
    A -->|company, year, query| S[Hybrid search<br>embeddings + BM25]
    S --> R[Re-ranker]
    R -->|best chunks| A
    A <--> C[Calculator]
    A --> V[Fact checker]
    V --> P[Answer with citations]
    E[SEC 10-K reports] --> I[Sections, tables, chunks]
    I --> S
```

1. **Ingest:** downloads 10-Ks from SEC EDGAR, splits them into the 23 standard Items, and rebuilds
   tables so numbers keep their label, period and column.
2. **Index:** makes token-sized chunks with company and year metadata, embedded with bge-small-en-v1.5.
3. **Retrieve:** hybrid search (embeddings + BM25, joined with Reciprocal Rank Fusion) plus a cross-encoder re-ranker.
4. **Agent:** the model chooses the company and year, searches as often as it needs, uses a calculator, and cites its sources.
5. **Add a company:** looks up the name in the SEC's company list, then embeds only the new reports.
6. **Protect the API credit:** a daily limit on questions and new companies, in total and per visitor. The offline version has no limit.

## Ask your own PDF

Drop a PDF on the page and ask about it. Answers cite the page, and you can open a picture of that page to check.

- **Reading:** pages with real text are read directly. Scanned pages go through OCR (RapidOCR), on the same computer.
- **Tables:** each figure is written next to its year when a row has exactly one figure per year. If not, no year is guessed.
- **Checks:** code compares each figure with its year, the calculator's inputs and the question's topic. If something is wrong,
  the model gets one second try. A figure that clearly belongs to another year is never shown as the answer.
- **Private:** the PDF lives in a temporary folder and its text only in memory. Both are wiped with the Wipe button,
  when another PDF is added, and when FinRAG stops. The limits are 200 MB and 1,000 pages.
- **Known limits:** text in columns on a scanned page can be mixed up, charts are not read, and the exams below did not test PDFs.

## Results with Claude

| Version | Score |
|---|---|
| Basic RAG | 9 of 12 |
| Hybrid and re-ranked results combined | 10 of 12 |
| Agent, on a larger and harder exam | 19 of 20 |
| Agent, after adding Tesla (two runs) | 21 and 22 of 22 |
| Agent, with multi-hop and trick questions added (see below) | 30 of 30 |

Scoring checks that the expected text appears in the answer. Both agent misses were correct figures
written in another form, such as "$3,620 million" instead of "$3.6 billion". Answers vary a little
between runs, so scores can too.

**How the 30 of 30 was checked:** it joins two runs. In the first, a bug in the marker let almost any answer pass
on 15 of the 30 questions. I fixed the marker and asked Claude those 15 again: 15 of 15 right, all fully traced.
The other 15 were marked correctly the first time.

## Local and fine-tuned models

FinRAG can also run on a small open model, with no API cost. I fine-tuned Qwen3.5 4B for this job
and gave the ordinary and the fine-tuned model the same two exams, with the same settings and the same marker.

| Exam | Qwen3.5 4B | Fine-tuned Qwen3.5 4B | Claude Opus 5.6 |
|---|---|---|---|
| Fresh: 28 questions on Nike and Starbucks | 22 (79%) | **26 (93%)** | not taken |
| Main: 30 questions on the first five companies | 23 (77%) | **29 (97%)** | 30 (100%) |

| Fresh exam, by skill | Qwen3.5 4B | Fine-tuned |
|---|---|---|
| Lookup | 9 of 12 | 11 of 12 |
| Multi-hop | 8 of 10 | 9 of 10 |
| Hallucination | 5 of 6 | 6 of 6 |
| Every citation and figure traced | 24 of 28 | 27 of 28 |

Both Qwen models took about 8 seconds a question on a free Colab T4 GPU. Claude has not taken the fresh exam,
so these results don't show how close the fine-tuned model is to Claude on new companies.

**Read the fresh exam first.** I chose the training habits after seeing the ordinary model's mistakes on the
main exam, so the main score may flatter the fine-tuned model. No company from either exam was used in training.

### On my own Mac, with no API

The fine-tuned model then sat both exams again on a MacBook Air (M3, 8 GB). To save memory, Ollama kept its working notes
in 8 bits there instead of the usual 16. One run each:

| Exam | Colab T4 | MacBook Air |
|---|---|---|
| Fresh | 26 of 28 | **27 of 28** |
| Main | 29 of 30 | **29 of 30** |
| Every citation and figure traced (fresh, main) | 27 of 28, 26 of 30 | 27 of 28, 26 of 30 |
| Average time per question (fresh, main) | about 8 s | 37 s, 30 s |

- **Same quality, about four times slower.** The one extra right answer is too small a gap to call the Mac better.
- **Slowest answer: 218 seconds.** That was the Converse question, where it ran out of steps.
- **Memory is the real limit.** After the exams, macOS had about 10.3 GB swapped to disk. That counts every open app, not only
  FinRAG, but it shows that 8 GB is tight. Close other big apps first.

### What the training did

- **Habits, not facts:** search again with better words, open a later report for an older year,
  use the calculator, cite sources, and refuse when the evidence is missing.
- **Data:** 262 examples about 12 other companies. The figures come from SEC filings, not from another model's answers.
- **Method:** LoRA (rank 16) with Unsloth, about 45 minutes on the T4. Only the model's own turns were graded.
  Loss on 12 examples kept aside fell from 0.342 to 0.019.
- **Running it:** the changes were merged into the model, squeezed to 4 bits (Q4_K_M) and loaded in Ollama.

### What it still gets wrong

- **OpenAI losses (Microsoft):** confidently wrong on both computers. On the Mac it said these losses "did not reduce
  Microsoft's net income in fiscal 2025". They did: the figure is in the fiscal 2026 report, and it only read the 2025 one.
  **The fact checker still showed a tick**, because the figure it quoted really is in the passage it cited.
- **Converse's share of Nike's revenue:** it ran out of steps on both computers. The ordinary model got this one right.
- **Starbucks coffeehouses:** on Colab it gave the North America count instead of the U.S. count. On the Mac it was right.

### How far to trust this

- Each model sat each exam once on each computer. On 28 questions, a gap of 4 could partly be luck.
- The training examples and both exams were all written for this project, so their wording is similar.
- One fresh answer was re-marked after the exam. The ordinary model said Nike spent "$3.0 billion" on buybacks,
  which is how Nike's report words it, but the marker only accepted $2,985 million, $2.99 billion or $2.98 billion.
  Accepting it raised the ordinary model from 21 to 22.

The Qwen answers and Claude's 15 re-checked answers are in `evals/results/`. To mark them again:

    python scripts/compare_models.py

## Fact checking

Plain Python checks every answer, with no extra LLM call. Each cited chunk must have been retrieved,
and each figure must appear in a cited chunk or a calculator result. The web page shows a tick or a warning.
This proves that a figure is in the evidence, not that it is the right figure for the question. The OpenAI answer above
is a real example: false, but with a tick.

The exam has 30 questions in three groups: lookup (17), multi-hop (7) and hallucination (6), which covers
missing data and false claims. In Claude's first run, all 30 answers passed this fact check too, which the marker bug
did not affect. The exam is small and self-written, so a high score doesn't mean the system is always right.

## Design choices

- **Hybrid search:** embeddings find similar meaning, and BM25 finds exact words. Filings need both.
- **Agent instead of one search:** questions that compare companies or years need several searches and a calculation.
- **Filter by company and year:** each search looks inside one report, so similar text from other reports can't mix in.
- **Fact checker in plain Python:** it gives the same result every time and adds no API cost.
- **Fine-tune habits, keep facts in the search index:** new reports only need indexing, not another training run.
- **NumPy instead of a vector database:** simple and fast enough for a few thousand chunks.

## Run it

    pip install -r requirements.txt
    export SEC_USER_AGENT="Your Name your@email.com"
    export ANTHROPIC_API_KEY="..."
    python scripts/build_index.py
    python scripts/ask.py "Compare the revenue growth of Apple, Microsoft and NVIDIA in fiscal 2026."

## Run it offline on a Mac

The whole app can run on a laptop with no internet and no API credit: the fine-tuned model in Ollama, the search models,
the reports and the web page. It needs Ollama, Python 3.11 or newer, and `finrag-tuned-q4.gguf` in the `models` folder.
That file and the search index are not in this repo.

    bash local/setup.sh                       # once, with internet
    .venv/bin/python local/run.py --test      # one question in the Terminal
    .venv/bin/python local/run.py             # the web page

`local/run.py` starts its own Ollama with memory-saving settings (8-bit working notes, one question at a time) and closes it
when you stop. Adding a company still needs the internet, and `SEC_USER_AGENT` set.

## Run it on a local model

Install [Ollama](https://ollama.com) and build the index first. Ollama's default context is too short for the
passages and cuts them off without an error, so make a model with a longer one. Save this as `Modelfile`:

    FROM qwen3.5:4b
    PARAMETER num_ctx 32768
    PARAMETER temperature 0
    PARAMETER presence_penalty 0

Then run `ollama create finrag-local -f Modelfile`, and in Python, with `src` on your PYTHONPATH:

    import anthropic
    from finrag.agent.agent import local_settings, run_agent
    from finrag.retrieve.rerank import load_reranker
    from finrag.retrieve.search import load_index

    client = anthropic.Anthropic(base_url="http://localhost:11434", api_key="local", timeout=300)
    answer, steps = run_agent(client, load_index(), load_reranker(),
                              "What was Apple's gross margin in fiscal 2026?",
                              settings=local_settings("finrag-local"))
    print(answer)

The fine-tuned weights and training examples are not in this repo. The training code is in `src/finrag/finetune.py`.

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

- Company reports are read as HTML 10-Ks from SEC EDGAR. An uploaded PDF is asked about on its own, not together with them.
- A tick means the figures can be traced, not that the answer is true.
- Table groups shown only by indentation can lose their heading.
- About a quarter of table rows are kept without column labels, because the columns don't line up.
- Each question is answered on its own, with no memory of earlier ones.
- The exam is small and checks figures, not the quality of longer analysis.

## Next steps

- Harder exam questions, averaged over three runs
- An exam for PDF questions
- Qdrant for a larger index, then Docker and hosting

This is a learning project, not investment advice.
