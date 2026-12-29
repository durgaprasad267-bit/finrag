"""Give the fine-tuned model both exams on this computer, with no internet.

    .venv/bin/python local/exam.py             both exams (58 questions)
    .venv/bin/python local/exam.py --first 2   only the first 2 questions of each

Every answer is saved at once. If it stops, run it again and it carries on.
"""
import argparse
import json
import os
import subprocess
import sys

import run                                   # local/run.py: starts Ollama and loads the model

EXAMS = {"main": ("evals/questions.json", ""), "fresh": ("evals/questions_fresh.json", "-fresh")}
COLAB, HERE = "finrag-tuned", "finrag-tuned-mac"      # the names of the results files


def read_tests(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compare(exam, path, ending):
    """Mark both computers' saved answers with the same marker, and list what changed."""
    from finrag.evals import is_correct, load_results
    right, slowest = {COLAB: {}, HERE: {}}, 0
    for name in right:
        for (_, question), r in load_results(f"evals/results/{name}{ending}.jsonl").items():
            for test in read_tests(path):
                if test["question"] == question:
                    right[name][question] = is_correct(r["answer"], test["must_have"])
            if name == HERE:
                slowest = max(slowest, r["seconds"])
    both = [q for q in right[HERE] if q in right[COLAB]]
    print(f"{exam:<5} | Mac {sum(right[HERE][q] for q in both)} of {len(both)}"
          f" | Colab {sum(right[COLAB][q] for q in both)} of {len(both)} | slowest answer {slowest:.0f}s")
    for q in both:
        if right[HERE][q] != right[COLAB][q]:
            print("      now", "RIGHT:" if right[HERE][q] else "WRONG:", q)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, help="only the first N questions of each exam")
    first = parser.parse_args().first
    run.prepare()
    if run.port_in_use(run.OLLAMA_PORT):
        run.stop("FinRAG is still running. Press Ctrl+C in its Terminal window first.")

    program = run.find_ollama()
    server = run.start_ollama(program)
    try:
        run.add_model(program)
        run.load_model()
        import anthropic
        from finrag.agent.agent import local_settings, run_agent
        from finrag.evals import run_evals
        from finrag.retrieve.rerank import load_reranker
        from finrag.retrieve.search import load_index
        index, reranker = load_index(), load_reranker(half=True)
        client = anthropic.Anthropic(base_url=run.OLLAMA, api_key="local", timeout=900, max_retries=0)

        def ask(question):
            try:
                return run_agent(client, index, reranker, question, settings=local_settings(run.MODEL))
            except (anthropic.InternalServerError, anthropic.BadRequestError) as error:
                return f"MODEL ERROR: {error}", []      # counts as wrong, and the exam goes on

        for exam, (path, ending) in EXAMS.items():
            print(f"\n===== {exam} exam =====")
            if first:
                with open("local/short-exam.json", "w", encoding="utf-8") as f:
                    json.dump(read_tests(path)[:first], f)
            run_evals(ask, path="local/short-exam.json" if first else path,
                      save_to=f"evals/results/{HERE}{ending}.jsonl")
        print("\nFINAL MARKS")
        for exam, (path, ending) in EXAMS.items():
            compare(exam, path, ending)
        run.warn_if_cut()
        if sys.platform == "darwin":
            print("Memory:", subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout.strip())
    except KeyboardInterrupt:
        print("\nStopped. Your finished answers are saved.")
    finally:
        server.terminate()
        server.wait(timeout=20)


if __name__ == "__main__":
    main()
