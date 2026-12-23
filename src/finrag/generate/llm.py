import anthropic
from finrag.generate.prompt import SYSTEM, build_prompt
from finrag.retrieve.rerank import retrieve

MODEL = "claude-opus-5-6"

def make_client(api_key):
    return anthropic.Anthropic(api_key=api_key)

def ask_llm(client, system, prompt):
    """Send one question to Claude and return (answer text, token usage)."""
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=system,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return "The model declined to answer this question.", response.usage
    text = "".join(b.text for b in response.content if b.type == "text")
    return text, response.usage

def answer(client, index, reranker, question, k=5, **filters):
    """The full RAG: find the chunks, build the prompt, write the answer."""
    results = retrieve(index, reranker, question, k=k, **filters)
    if not results:
        return "I can't find that in these reports.", [], None
    text, usage = ask_llm(client, SYSTEM, build_prompt(question, results))
    return text, results, usage
