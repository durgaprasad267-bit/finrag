import re
from finrag.retrieve.rerank import retrieve

MODEL = "claude-opus-5-6"

SYSTEM = """You are FinRAG, an assistant that answers questions about company 10-K reports.
You have reports for Apple (AAPL), Microsoft (MSFT) and NVIDIA (NVDA), fiscal years 2024, 2025 and 2026.
Rules:
1. Use only what the search tool returns. Never use your own knowledge.
2. Search once per company and fiscal year you need. If a search misses, try again with different words.
3. A report also shows earlier years, so one search can give you both years for a comparison.
4. Use the calculator for all maths.
5. After every fact, cite the chunk ID, like [AAPL_2026_0082].
6. Always state the fiscal year and the units. Copy figures exactly as they appear.
7. If the reports don't contain the answer, say: "I can't find that in these reports."
Keep answers short and clear."""

TOOLS = [
    {"name": "search_reports",
     "description": "Search one company's 10-K report for one fiscal year.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "What to look for, e.g. 'total revenue'"},
         "ticker": {"type": "string", "enum": ["AAPL", "MSFT", "NVDA"]},
         "fiscal_year": {"type": "integer", "enum": [2024, 2025, 2026]}},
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

def run_tool(name, args, index, reranker):
    """Run the tool Claude asked for and return its result as text."""
    if name == "calculator":
        return calculate(args["expression"])
    results = retrieve(index, reranker, args["query"], k=4,
                       ticker=args["ticker"], fiscal_year=args["fiscal_year"])
    return "\n\n".join(f"[{c['id']}] {c['text']}" for _, c in results) or "No results."

def run_agent(client, index, reranker, question, max_turns=10):
    """Let Claude use tools until it is ready to answer. Returns (answer, steps)."""
    messages = [{"role": "user", "content": question}]
    steps = []
    for _ in range(max_turns):
        response = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=messages)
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
                output, failed = run_tool(block.name, block.input, index, reranker), False
            except Exception as error:
                output, failed = f"Error: {error}", True
            steps.append((block.name, block.input, output))
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": output, "is_error": failed})
        messages.append({"role": "user", "content": results})
    return "I ran out of steps before finding the answer.", steps
