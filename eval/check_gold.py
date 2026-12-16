"""Run every gold query in eval/questions.yaml and show its result for manual checking.

Run from the project root:
    uv run python -m eval.check_gold            # all questions
    uv run python -m eval.check_gold q010 q050  # only these ids

It also checks the file's structure (unique ids, required fields, expected/gold match).
"""

import sys
from collections import Counter
from pathlib import Path

import yaml

from agent.db import QueryError, run_query

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.yaml"
REQUIRED = ("id", "split", "question", "expected", "order_matters", "difficulty", "category", "language")


def load_questions() -> list[dict]:
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["questions"]


def check_structure(questions: list[dict]) -> list[str]:
    problems = []
    ids = Counter(q.get("id") for q in questions)
    problems += [f"duplicate id: {i}" for i, n in ids.items() if n > 1]
    for q in questions:
        missing = [k for k in REQUIRED if k not in q]
        if missing:
            problems.append(f"{q.get('id')}: missing {missing}")
        if q.get("expected") == "result" and not q.get("gold_sql"):
            problems.append(f"{q['id']}: expected result but no gold_sql")
        if q.get("expected") == "no_answer" and q.get("gold_sql"):
            problems.append(f"{q['id']}: expected no_answer but has gold_sql")
    return problems


def main() -> None:
    questions = load_questions()
    wanted = set(sys.argv[1:])
    if wanted:
        questions = [q for q in questions if q["id"] in wanted]

    problems = check_structure(load_questions())
    print("Structure:", "OK" if not problems else f"{len(problems)} problem(s)")
    for p in problems:
        print("  -", p)

    failed = 0
    for q in questions:
        print("\n" + "=" * 70)
        print(f"{q['id']} [{q['split']}, {q['difficulty']}, {q['category']}] {q['question']}")
        if q["expected"] == "no_answer":
            print("  (no_answer question, nothing to run)")
            continue
        try:
            result = run_query(q["gold_sql"])
        except QueryError as e:
            failed += 1
            print("  ERROR:", str(e).splitlines()[0])
            continue
        df = result.df
        print(f"  {len(df)} row(s), {result.elapsed_ms} ms")
        print(df.head(10).to_string(index=False))

    print("\n" + "=" * 70)
    print(f"Ran {len(questions)} question(s); {failed} gold query error(s).")


if __name__ == "__main__":
    main()