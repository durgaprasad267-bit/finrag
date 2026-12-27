import json
from finrag.verify import check_answer

def is_correct(answer, must_have):
    """Each group lists different ways to write one fact. The answer needs one from every group."""
    text = answer.lower().replace("’", "'")
    return all(any(option.lower() in text for option in group) for group in must_have)

def run_evals(agent_fn, runs=1, path="evals/questions.json"):
    """Sit the exam. agent_fn takes a question and returns (answer, steps). Prints a score per skill."""
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)
    scores, traced = {}, []
    for run in range(1, runs + 1):
        for number, test in enumerate(tests, 1):
            answer, steps = agent_fn(test["question"])
            correct = is_correct(answer, test["must_have"])
            check = check_answer(answer, steps)
            clean = not check["bad_citations"] and not check["untraced_figures"]
            scores.setdefault(test.get("skill", "lookup"), []).append(correct)
            traced.append(clean)
            print("PASS" if correct else "FAIL", "✅" if clean else "⚠️", f"run {run} | {number} |", test["question"])
            if not correct:
                print("      needed:", test["must_have"], "\n      said:", answer[:400].replace("\n", " "))
            if not clean:
                print("      not traced:", check["bad_citations"] + check["untraced_figures"])
    print()
    for skill, results in scores.items():
        print(f"{skill:<14} {sum(results)} of {len(results)} ({sum(results) / len(results):.0%})")
    every = [r for results in scores.values() for r in results]
    print(f"{'TOTAL':<14} {sum(every)} of {len(every)} ({sum(every) / len(every):.0%})")
    print(f"{'Fully traced':<14} {sum(traced)} of {len(traced)} ({sum(traced) / len(traced):.0%})")
