"""Mark every saved exam answer again with the same marker: python scripts/compare_models.py"""
import json
import os
import sys

sys.path.insert(0, "src")
from finrag.evals import is_correct, load_results

EXAMS = {"main": ("evals/questions.json", ""), "fresh": ("evals/questions_fresh.json", "-fresh")}
MODELS = ["qwen3.5-4b", "finrag-tuned", "finrag-tuned-mac"]
SKILLS = ["lookup", "multi-hop", "hallucination"]

def score(model, exam, only_saved=False):
    """Return the marks for one model on one exam: right answers per skill, and answers fully traced.
    only_saved skips questions with no saved answer, for a model that re-sat only part of the exam."""
    path, ending = EXAMS[exam]
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)
    results_path = f"evals/results/{model}{ending}.jsonl"
    if not os.path.exists(results_path):
        raise SystemExit(f"Missing results: {results_path}")
    saved = load_results(results_path)
    marks = {skill: [] for skill in SKILLS}
    traced = 0
    for test in tests:
        if only_saved and (1, test["question"]) not in saved:
            continue
        result = saved[(1, test["question"])]        # stops here if a question was never answered
        marks[test["skill"]].append(is_correct(result["answer"], test["must_have"]))
        traced += not result["not_traced"]
    return marks, traced

def show(exam, model, marks, traced):
    right = sum(sum(m) for m in marks.values())
    total = sum(len(m) for m in marks.values())
    skills = ", ".join(f"{skill} {sum(m)}/{len(m)}" for skill, m in marks.items())
    print(f"{exam:<5} | {model:<15} | {right} of {total} right | {traced} traced | {skills}")

if __name__ == "__main__":
    for exam in EXAMS:
        for model in MODELS:
            show(exam, model, *score(model, exam))
    # Claude answered again only the 15 questions that the old marker had marked too loosely
    show("main", "claude-opus-5-6", *score("claude-opus-5-6", "main", only_saved=True))
