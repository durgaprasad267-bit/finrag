import json
import os
import time
from finrag.verify import check_answer

def is_correct(answer, must_have):
    """Each group lists different ways to write one fact. The answer needs one from every group."""
    text = answer.lower().replace("’", "'")
    # A group with one spelling can be plain text. Put it in a list, or Python checks it letter by letter.
    groups = [[g] if isinstance(g, str) else g for g in must_have]
    return all(any(option.lower() in text for option in group) for group in groups)

def load_results(save_to):
    """Read the questions already answered, as {(run, question): result}."""
    if not save_to or not os.path.exists(save_to):
        return {}
    with open(save_to, encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    return {(r["run"], r["question"]): r for r in results}

def save_result(save_to, result):
    """Add one line to the results file straight away, so a disconnect loses nothing."""
    folder = os.path.dirname(save_to)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(save_to, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")

def mark(answer, steps, test):
    """Mark one answer: is it correct, and can every citation and figure be traced?"""
    check = check_answer(answer, steps)
    return {"correct": is_correct(answer, test["must_have"]),
            "not_traced": check["bad_citations"] + check["untraced_figures"]}

def print_scores(results):
    """Print a score per skill, the total, and the average time."""
    scores = {}
    for r in results:
        scores.setdefault(r["skill"], []).append(r["correct"])
    scores["TOTAL"] = [r["correct"] for r in results]
    scores["Fully traced"] = [not r["not_traced"] for r in results]
    print()
    for name, marks in scores.items():
        print(f"{name:<14} {sum(marks)} of {len(marks)} ({sum(marks) / len(marks):.0%})")
    print(f"{'Average time':<14} {sum(r['seconds'] for r in results) / len(results):.0f} seconds a question")

def run_evals(agent_fn, runs=1, path="evals/questions.json", save_to=None):
    """Sit the exam. agent_fn takes a question and returns (answer, steps).
    With save_to, each result is saved at once, and a second run carries on where the first stopped."""
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)
    done, results = load_results(save_to), []
    for run in range(1, runs + 1):
        for number, test in enumerate(tests, 1):
            result = done.get((run, test["question"]))
            saved = " (saved earlier)" if result else ""
            if not result:
                start = time.time()
                answer, steps = agent_fn(test["question"])
                result = {"run": run, "question": test["question"], "skill": test.get("skill", "lookup"),
                          "answer": answer, "steps": [[name, args] for name, args, _ in steps],
                          "seconds": round(time.time() - start, 1), **mark(answer, steps, test)}
                if save_to:
                    save_result(save_to, result)
            results.append(result)
            print("PASS" if result["correct"] else "FAIL", "⚠️" if result["not_traced"] else "✅",
                  f"run {run} | {number} | {result['seconds']:.0f}s |", test["question"] + saved, flush=True)
            if not result["correct"]:
                print("      needed:", test["must_have"], "\n      said:", result["answer"][:400].replace("\n", " "))
            if result["not_traced"]:
                print("      not traced:", result["not_traced"])
    print_scores(results)
    return results
