"""Judge the plain-language answers with an LLM (faithfulness + completeness).

Usage (from the project root):
    uv run python -m eval.answer_eval                     # 30 dev questions
    uv run python -m eval.answer_eval --limit 15
    uv run python -m eval.answer_eval --rejudge eval/runs/<file>_answers.jsonl
    uv run python -m eval.answer_eval --calibrate eval/runs/<file>_answers_review.csv

Steps:
  1. Run the agent WITH answers on dev questions.
  2. Only answers whose SQL result is correct are judged (so we test the sentence, not the SQL).
  3. A judge LLM checks each answer against the same table preview the answer-writer saw.
  4. Results: eval/runs/<timestamp>_answers.jsonl and a CSV for manual calibration.

Calibration: open the CSV, fill the human_faithful column with yes/no for ~15 rows,
then run with --calibrate to see how often you and the judge agree.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from agent.agent_graph import run_agent
from agent.answer import _table_preview
from agent.config import JUDGE_MODEL
from agent.llm import client
from agent.prompts import business_context
from eval.scorer import score

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.yaml"
RUNS_DIR = EVAL_DIR / "runs"

JUDGE_SYSTEM_PROMPT_TEMPLATE = """\
You are a strict reviewer of answers written for business users about a database query result.

Context you may treat as known (it is not an unsupported claim):
- The data belongs to {company} ({business}).
- All money values are in {currency_name} ({currency_symbol}).
- The user sees the full result table (and a chart when useful) next to the answer.

You get: the user's question, how the query answered it, the result table (possibly a preview),
and the written answer. Judge the ANSWER only, using the table as the single source of truth.

faithful = true only if EVERY number, name and claim in the answer is supported by the table or by
the query explanation. Allowed: rounding and formatting ({currency_symbol} 6.11M for 6108492.27, "about 97%"),
restating assumptions from the explanation, describing which row is highest/lowest if the table shows it.
Not allowed: numbers not in the table, wrong numbers, invented causes or reasons, trends the table
does not show, or facts from outside the data.

complete = true if the answer addresses what was asked. Because the full table is shown next to it,
the answer does NOT need to list every row: for tables with many rows, a summary of the key points
(highest, lowest, trend, top items) counts as complete. Mark complete = false only if the answer misses
the point of the question, answers a different question, or leaves out something the question
specifically asked for.

unsupported_claims: list each unsupported or wrong statement (empty list if none).
reason: one short sentence explaining your verdict.
"""


class JudgeVerdict(BaseModel):
    faithful: bool
    complete: bool
    unsupported_claims: list[str]
    reason: str


def judge(question: str, explanation: str, table: str, answer: str) -> JudgeVerdict:
    user_message = (
        f"Question: {question}\n\n"
        f"How the query answered it: {explanation or 'n/a'}\n\n"
        f"Result table:\n{table}\n\n"
        f"Answer to judge:\n{answer}"
    )
    response = client.responses.parse(
        model=JUDGE_MODEL,
        input=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT_TEMPLATE.format(**business_context())},
            {"role": "user", "content": user_message},
        ],
        text_format=JudgeVerdict,
    )
    if response.output_parsed is None:
        raise RuntimeError("Judge returned no verdict.")
    return response.output_parsed


def load_questions(limit: int) -> list[dict]:
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = yaml.safe_load(f)["questions"]
    questions = [q for q in questions if q["split"] == "dev" and q["expected"] == "result"]
    return questions[:limit]


def run(limit: int) -> None:
    questions = load_questions(limit)
    print(f"Judging answers for up to {len(questions)} dev questions (judge model: {JUDGE_MODEL})\n")

    records = []
    skipped = 0
    for i, q in enumerate(questions, start=1):
        result = run_agent(q["question"], with_answer=True)
        if not score(q, result).correct or result.df is None:
            skipped += 1
            print(f"[{i:>2}/{len(questions)}] SKIP {q['id']}  (SQL result not correct)")
            continue

        table = _table_preview(result.df)
        verdict = judge(q["question"], result.explanation, table, result.answer)
        records.append({
            "id": q["id"],
            "question": q["question"],
            "explanation": result.explanation,
            "table": table,
            "answer": result.answer,
            "judge_faithful": verdict.faithful,
            "judge_complete": verdict.complete,
            "unsupported_claims": verdict.unsupported_claims,
            "judge_reason": verdict.reason,
        })
        mark = "OK  " if verdict.faithful and verdict.complete else "FLAG"
        print(f"[{i:>2}/{len(questions)}] {mark} {q['id']}  faithful={verdict.faithful} complete={verdict.complete}")

    _report_and_save(records, skipped)


def _report_and_save(records: list[dict], skipped: int) -> None:
    n = len(records)
    print("\n" + "=" * 60)
    if not n:
        print("No answers judged.")
        return
    faithful = sum(r["judge_faithful"] for r in records)
    complete = sum(r["judge_complete"] for r in records)
    print(f"Judged: {n} answers ({skipped} skipped because the SQL result was wrong)")
    print(f"Faithful: {faithful}/{n} = {100 * faithful / n:.1f}%")
    print(f"Complete: {complete}/{n} = {100 * complete / n:.1f}%")

    flagged = [r for r in records if not (r["judge_faithful"] and r["judge_complete"])]
    if flagged:
        print("\nFlagged answers (read these yourself):")
        for r in flagged:
            print(f"\n  {r['id']}: {r['question']}")
            print(f"    answer: {r['answer']}")
            print(f"    judge:  {r['judge_reason']}")
            for claim in r["unsupported_claims"]:
                print(f"      - unsupported: {claim}")

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = RUNS_DIR / f"{stamp}_answers.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    csv_path = RUNS_DIR / f"{stamp}_answers_review.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "answer", "judge_faithful", "judge_reason", "human_faithful"])
        for r in records:
            writer.writerow([r["id"], r["question"], r["answer"],
                             "yes" if r["judge_faithful"] else "no", r["judge_reason"], ""])

    print(f"\nSaved: {jsonl_path}")
    print(f"For calibration, fill 'human_faithful' (yes/no) in: {csv_path}")


def rejudge(jsonl_path: Path) -> None:
    """Judge saved answers again (e.g. after changing the judge prompt) without re-running the agent."""
    with jsonl_path.open(encoding="utf-8") as f:
        saved = [json.loads(line) for line in f if line.strip()]
    print(f"Re-judging {len(saved)} saved answers (judge model: {JUDGE_MODEL})\n")
    records = []
    for i, r in enumerate(saved, start=1):
        verdict = judge(r["question"], r["explanation"], r["table"], r["answer"])
        r.update({
            "judge_faithful": verdict.faithful,
            "judge_complete": verdict.complete,
            "unsupported_claims": verdict.unsupported_claims,
            "judge_reason": verdict.reason,
        })
        records.append(r)
        mark = "OK  " if verdict.faithful and verdict.complete else "FLAG"
        print(f"[{i:>2}/{len(saved)}] {mark} {r['id']}  faithful={verdict.faithful} complete={verdict.complete}")
    _report_and_save(records, skipped=0)


def calibrate(csv_path: Path) -> None:
    """Agreement between your labels and the judge's, on rows you filled in."""
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["human_faithful"].strip().lower() in {"yes", "no"}]
    if not rows:
        print("No rows with human_faithful = yes/no yet.")
        return

    agree = [r for r in rows if r["human_faithful"].strip().lower() == r["judge_faithful"].strip().lower()]
    disagree = [r for r in rows if r not in agree]
    print(f"Labelled rows: {len(rows)}")
    print(f"Agreement with the judge: {len(agree)}/{len(rows)} = {100 * len(agree) / len(rows):.1f}%")
    for r in disagree:
        print(f"\n  {r['id']}: you said {r['human_faithful']}, judge said {r['judge_faithful']}")
        print(f"    answer: {r['answer']}")
        print(f"    judge:  {r['judge_reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-as-judge for answer quality.")
    parser.add_argument("--limit", type=int, default=30, help="number of dev questions to try")
    parser.add_argument("--calibrate", type=Path, help="CSV with your human_faithful labels")
    parser.add_argument("--rejudge", type=Path, help="saved _answers.jsonl to judge again")
    args = parser.parse_args()

    if args.calibrate:
        calibrate(args.calibrate)
    elif args.rejudge:
        rejudge(args.rejudge)
    else:
        run(args.limit)


if __name__ == "__main__":
    main()