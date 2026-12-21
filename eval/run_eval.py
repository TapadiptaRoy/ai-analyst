"""Run the eval set through the pipeline and report accuracy.

Usage (from the project root):
    uv run python -m eval.run_eval --split dev
    uv run python -m eval.run_eval --split dev --no-semantic
    uv run python -m eval.run_eval --ids q001 q005
    uv run python -m eval.run_eval --split dev --limit 10

Each run is saved to eval/runs/<timestamp>_<label>.jsonl
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from agent.pipeline import run_pipeline
from eval.scorer import score

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.yaml"
RUNS_DIR = EVAL_DIR / "runs"


def load_questions(split: str | None, ids: list[str] | None, limit: int | None) -> list[dict]:
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = yaml.safe_load(f)["questions"]
    if split:
        questions = [q for q in questions if q["split"] == split]
    if ids:
        wanted = set(ids)
        questions = [q for q in questions if q["id"] in wanted]
    if limit:
        questions = questions[:limit]
    return questions


def run(questions: list[dict], use_semantic: bool) -> list[dict]:
    records = []
    total = len(questions)
    for i, q in enumerate(questions, start=1):
        result = run_pipeline(q["question"], use_semantic=use_semantic)
        s = score(q, result)
        records.append({
            "id": q["id"],
            "split": q["split"],
            "category": q["category"],
            "difficulty": q["difficulty"],
            "language": q["language"],
            "question": q["question"],
            "correct": s.correct,
            "reason": s.reason,
            "sql": result.safe_sql or result.sql,
            "explanation": result.explanation,
            "error_stage": result.error_stage,
            "error": (result.error or "").splitlines()[0] if result.error else None,
            "rows": None if result.df is None else len(result.df),
            "llm_ms": result.llm_ms,
            "db_ms": result.db_ms,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
        })
        mark = "OK  " if s.correct else "FAIL"
        print(f"[{i:>3}/{total}] {mark} {q['id']}  {s.reason}")
    return records


def _accuracy_table(records: list[dict], key: str) -> None:
    groups = defaultdict(list)
    for r in records:
        groups[r[key]].append(r["correct"])
    print(f"\nBy {key}:")
    for name in sorted(groups):
        vals = groups[name]
        print(f"  {name:<14} {sum(vals):>3}/{len(vals):<3}  {100 * sum(vals) / len(vals):5.1f}%")


def summarise(records: list[dict]) -> None:
    n = len(records)
    if not n:
        print("No questions run.")
        return
    correct = sum(r["correct"] for r in records)

    print("\n" + "=" * 60)
    print(f"Execution accuracy: {correct}/{n} = {100 * correct / n:.1f}%")
    _accuracy_table(records, "difficulty")
    _accuracy_table(records, "category")
    _accuracy_table(records, "language")

    print("\nOutcomes:")
    reasons = Counter(r["reason"].split(" (")[0].split(":")[0] for r in records)
    for reason, count in reasons.most_common():
        print(f"  {reason:<22} {count}")

    llm_ms = [r["llm_ms"] for r in records if r["llm_ms"]]
    tokens_in = sum(r["input_tokens"] for r in records)
    tokens_out = sum(r["output_tokens"] for r in records)
    if llm_ms:
        llm_ms.sort()
        p50 = llm_ms[len(llm_ms) // 2]
        p95 = llm_ms[min(len(llm_ms) - 1, int(len(llm_ms) * 0.95))]
        print(f"\nLLM latency: p50 {p50:.0f} ms, p95 {p95:.0f} ms")
    print(f"Tokens: {tokens_in:,} in / {tokens_out:,} out "
          f"(avg {tokens_in // n:,} in / {tokens_out // n:,} out per question)")


def save(records: list[dict], label: str) -> Path:
    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RUNS_DIR / f"{stamp}_{label}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the text-to-SQL eval.")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-semantic", action="store_true", help="schema names only (ablation)")
    args = parser.parse_args()

    questions = load_questions(args.split, args.ids, args.limit)
    use_semantic = not args.no_semantic
    print(f"Running {len(questions)} question(s), semantic layer: {'on' if use_semantic else 'off'}\n")

    records = run(questions, use_semantic)
    summarise(records)

    label = f"{args.split or 'custom'}_{'semantic' if use_semantic else 'nosemantic'}"
    path = save(records, label)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()