"""Measure schema linking: does link(question) find every table the gold SQL uses?

No LLM calls (only cheap embedding calls). Run from the project root:
    uv run python -m eval.linking_eval
    uv run python -m eval.linking_eval --top-n 4
    uv run python -m eval.linking_eval --split dev
"""

import argparse
from collections import Counter
from pathlib import Path

import sqlglot
import yaml
from sqlglot import exp

import agent.schema_linker as linker

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.yaml"


def gold_tables(sql: str) -> set[str]:
    """Real tables used by a SQL query (CTE names excluded)."""
    tree = sqlglot.parse_one(sql, read="postgres")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    return {t.name.lower() for t in tree.find_all(exp.Table) if t.name and t.name.lower() not in ctes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--top-n", type=int, help="override TOP_N (cards kept after merging)")
    args = parser.parse_args()

    if args.top_n:
        linker.TOP_N = args.top_n

    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = [q for q in yaml.safe_load(f)["questions"] if q["expected"] == "result"]
    if args.split:
        questions = [q for q in questions if q["split"] == args.split]

    n = len(questions)
    full_recall = 0
    fallbacks = 0
    needed_total = chosen_total = extra_total = 0
    missing_rows = []
    missing_counter = Counter()

    print(f"Linking {n} questions (TOP_N={linker.TOP_N}, VECTOR_K={linker.VECTOR_K}, "
          f"KEYWORD_K={linker.KEYWORD_K})\n")

    for q in questions:
        needed = gold_tables(q["gold_sql"])
        result = linker.link(q["question"])
        chosen = set(result.tables)

        missing = needed - chosen
        extra = chosen - needed

        needed_total += len(needed)
        chosen_total += len(chosen)
        extra_total += len(extra)
        fallbacks += result.fallback

        if missing:
            missing_rows.append((q["id"], q["question"], sorted(missing), sorted(chosen)))
            missing_counter.update(missing)
        else:
            full_recall += 1

    print("=" * 60)
    print(f"Full recall:            {full_recall}/{n} = {100 * full_recall / n:.1f}%")
    print(f"Avg tables needed:      {needed_total / n:.2f}")
    print(f"Avg tables chosen:      {chosen_total / n:.2f}   (before linking: 9)")
    print(f"Avg extra tables:       {extra_total / n:.2f}")
    print(f"Fallbacks (all tables): {fallbacks}")

    if missing_counter:
        print("\nMost often missing tables:")
        for table, count in missing_counter.most_common():
            print(f"  {table:<22} {count}")

        print("\nQuestions with missing tables:")
        for qid, question, missing, chosen in missing_rows:
            print(f"  {qid}  missing {missing}")
            print(f"        Q: {question}")
            print(f"        chosen: {chosen}")


if __name__ == "__main__":
    main()