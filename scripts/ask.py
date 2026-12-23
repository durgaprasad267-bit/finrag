"""Ask FinRAG a question: python scripts/ask.py "What was Apple's revenue in 2026?" """
import sys

import anthropic

sys.path.insert(0, "src")
from finrag.agent.agent import run_agent
from finrag.retrieve.rerank import load_reranker
from finrag.retrieve.search import load_index

text, steps = run_agent(anthropic.Anthropic(), load_index(), load_reranker(), sys.argv[1])
for name, args, _ in steps:
    print("tool:", name, args)
print("\n" + text)
