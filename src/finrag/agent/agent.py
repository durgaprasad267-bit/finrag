import re
from finrag.retrieve.rerank import retrieve

MODEL = "claude-opus-5-6"

# What we send with every request to Claude
CLAUDE = {"model": MODEL, "max_tokens": 16000, "cache_control": {"type": "ephemeral"},
          "output_config": {"effort": "medium"},
          "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

def local_settings(model, thinking=False):
    """What we send to a local model. The Claude-only extras are left out."""
    return {"model": model, "max_tokens": 4096, "extra_body": {
        "temperature": 0, "thinking": {"type": "enabled" if thinking else "disabled"}}}

SYSTEM = """You are FinRAG, an assistant that answers questions about company 10-K reports.
You have these reports (ticker: fiscal years):
{reports}
Rules:
1. Use only what the search tool returns. Never use your own knowledge.
2. Search once per company and fiscal year you need. If a search misses, try again with different words.
3. A report also shows earlier years, so one search can give you both years for a comparison.
4. If the question gives no year, use that company's newest report.
5. Use the calculator for all maths.
6. After every fact, cite the chunk ID, like [AAPL_2026_0082].
7. Always state the fiscal year and the units. Copy figures exactly as they appear.
8. If the reports don't contain the answer, say: "I can't find that in these reports."
Keep answers short and clear."""

def available_reports(index):
    """List the fiscal years we have for each ticker, read from the index itself."""
    reports = {}
    for c in index["chunks"]:
        reports.setdefault(c["ticker"], set()).add(c["fiscal_year"])
    return {ticker: sorted(years) for ticker, years in sorted(reports.items())}

def make_tools(reports):
    """Build the tool menu, offering only the companies and years we have."""
    years = sorted({y for ys in reports.values() for y in ys})
    return [
        {"name": "search_reports",
         "description": "Search one company's 10-K report for one fiscal year.",
         "input_schema": {"type": "object", "properties": {
             "query": {"type": "string", "description": "What to look for, e.g. 'total revenue'"},
             "ticker": {"type": "string", "enum": list(reports)},
             "fiscal_year": {"type": "integer", "enum": years}},
             "required": ["query", "ticker", "fiscal_year"]}},
        {"name": "calculator",
         "description": "Work out a sum with + - * / and brackets, e.g. '(478834 - 416161) / 416161 * 100'.",
         "input_schema": {"type": "object", "properties": {
             "expression": {"type": "string"}}, "required": ["expression"]}},
    ]

def calculate(expression):
    """Work out a sum, allowing only numbers and + - * / ( )."""
    expression = expression.replace(",", "")
    if not re.fullmatch(r"[\d.+\-*/() ]+", expression) or "**" in expression:
        raise ValueError("only numbers and + - * / ( ) are allowed")
    return str(round(eval(expression), 4))

def run_tool(name, args, index, reranker, reports):
    """Run the tool the model asked for and return its result as text."""
    if name == "calculator":
        return calculate(args["expression"])
    ticker, year = args["ticker"], args["fiscal_year"]
    if year not in reports.get(ticker, []):
        return f"There is no {ticker} report for {year}. Available years: {reports.get(ticker, [])}"
    results = retrieve(index, reranker, args["query"], k=4, ticker=ticker, fiscal_year=year)
    return "\n\n".join(f"[{c['id']}] {c['text']}" for _, c in results) or "No results."

def run_agent(client, index, reranker, question, max_turns=10, settings=CLAUDE):
    """Let the model use tools until it is ready to answer. Returns (answer, steps)."""
    reports = available_reports(index)
    system = SYSTEM.format(reports="\n".join(f"- {t}: {ys}" for t, ys in reports.items()))
    tools = make_tools(reports)
    messages = [{"role": "user", "content": question}]
    steps = []
    for _ in range(max_turns):
        response = client.beta.messages.create(
            system=system, tools=tools, messages=messages, **settings)
        if response.stop_reason == "refusal":
            return "The model declined to answer this question.", steps
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text"), steps

        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                output, failed = run_tool(block.name, block.input, index, reranker, reports), False
            except Exception as error:
                output, failed = f"Error: {error}", True
            steps.append((block.name, block.input, output))
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": output, "is_error": failed})
        messages.append({"role": "user", "content": results})
    return "I ran out of steps before finding the answer.", steps
