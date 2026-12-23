import json

def passes(text, must_have):
    """Every item must appear. If an item is a list, any one of its options will do."""
    text = text.replace("’", "'")
    return all(any(option in text for option in ([m] if isinstance(m, str) else m))
               for m in must_have)

def run_evals(answer_fn, path="evals/questions.json"):
    """answer_fn takes a question and returns the answer text."""
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)
    passed = 0
    for n, t in enumerate(tests, start=1):
        text = answer_fn(t["question"])
        ok = passes(text, t["must_have"])
        passed += ok
        print("PASS" if ok else "FAIL", n, "|", t["question"])
        if not ok:
            print("      needed:", t["must_have"])
            print("      said:", text[:400].replace("\n", " "))
    print(f"\nScore: {passed} of {len(tests)} ({passed / len(tests):.0%})")
