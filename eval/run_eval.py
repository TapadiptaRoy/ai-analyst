"""Run the eval set through the pipeline (or the self-correcting agent) and report accuracy.

Usage (from the project root):
    uv run python -m eval.run_eval --split dev
    uv run python -m eval.run_eval --split dev --linking
    uv run python -m eval.run_eval --split dev --agent          # self-correcting agent (with linking)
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


def run(questions: list[dict], use_semantic: bool, use_linking: bool, use_agent: bool) -> list[dict]:
    if use_agent:
        from agent.agent_graph import run_agent  # imported only when needed

    records = []
    total = len(questions)
    for i, q in enumerate(questions, start=1):
        if use_agent:
            result = run_agent(q["question"], use_linking=use_linking, with_answer=False)
        else:
            result = run_pipeline(q["question"], use_semantic=use_semantic, use_linking=use_linking)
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
            "linked_tables": result.linked_tables,
            "attempts": result.attempts,
            "corrections": result.corrections,
            "link_ms": result.link_ms,
            "llm_ms": result.llm_ms,
            "db_ms": result.db_ms,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
        })
        mark = "OK  " if s.correct else "FAIL"
        retry = f"  (attempts: {result.attempts})" if result.attempts > 1 else ""
        print(f"[{i:>3}/{total}] {mark} {q['id']}  {s.reason}{retry}")
    return records


def _accuracy_table(records: list[dict], key: str) -> None:
    groups = defaultdict(list)
    for r in records:
        groups[r[key]].append(r["correct"])
    print(f"\nBy {key}:")
    for name in sorted(groups):
        vals = groups[name]
        print(f"  {name:<14} {sum(vals):>3}/{len(vals):<3}  {100 * sum(vals) / len(vals):5.1f}%")


def _percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))]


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

    retried = [r for r in records if r["attempts"] > 1]
    if retried:
        rescued = sum(r["correct"] for r in retried)
        triggers = Counter(c.split(":")[0] for r in retried for c in r["corrections"])
        print(f"\nSelf-correction: {len(retried)} question(s) retried, {rescued} of them ended correct")
        print("  triggers: " + ", ".join(f"{k} {v}" for k, v in triggers.most_common()))

    linked = [len(r["linked_tables"]) for r in records if r["linked_tables"]]
    if linked:
        link_ms = [r["link_ms"] for r in records if r["link_ms"]]
        print(f"\nSchema linking: avg {sum(linked) / len(linked):.2f} tables per question "
              f"(p50 {_percentile(link_ms, 0.5):.0f} ms)")

    llm_ms = [r["llm_ms"] for r in records if r["llm_ms"]]
    if llm_ms:
        print(f"LLM latency: p50 {_percentile(llm_ms, 0.5):.0f} ms, p95 {_percentile(llm_ms, 0.95):.0f} ms")

    tokens_in = sum(r["input_tokens"] for r in records)
    tokens_out = sum(r["output_tokens"] for r in records)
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
    parser.add_argument("--linking", action="store_true", help="use schema linking")
    parser.add_argument("--agent", action="store_true", help="self-correcting agent (turns on linking)")
    args = parser.parse_args()

    if args.no_semantic and (args.linking or args.agent):
        parser.error("--linking/--agent need the semantic layer; do not combine with --no-semantic")

    use_semantic = not args.no_semantic
    use_linking = args.linking or args.agent
    questions = load_questions(args.split, args.ids, args.limit)
    print(f"Running {len(questions)} question(s), semantic layer: {'on' if use_semantic else 'off'}, "
          f"linking: {'on' if use_linking else 'off'}, agent: {'on' if args.agent else 'off'}\n")

    records = run(questions, use_semantic, use_linking, args.agent)
    summarise(records)

    label = (f"{args.split or 'custom'}_{'semantic' if use_semantic else 'nosemantic'}"
             f"{'_linking' if use_linking else ''}{'_agent' if args.agent else ''}")
    path = save(records, label)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()