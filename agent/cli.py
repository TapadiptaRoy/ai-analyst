"""Ask questions in the terminal: uv run python -m agent.cli"""

import pandas as pd

from agent.pipeline import run_pipeline

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

PREVIEW_ROWS = 20


def main() -> None:
    print("AI Analyst (text-to-SQL). Type 'exit' to quit.\n")
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        r = run_pipeline(question)

        if r.sql:
            print("\nSQL:\n" + (r.safe_sql or r.sql))
        if r.explanation:
            print("\nExplanation:", r.explanation)

        if r.error:
            print(f"\n[{r.error_stage}] {r.error.splitlines()[0]}")
        else:
            print(f"\nResult ({len(r.df):,} rows):")
            print(r.df.head(PREVIEW_ROWS).to_string(index=False))

        print(
            f"\nLLM {r.llm_ms:.0f} ms | DB {r.db_ms:.0f} ms | "
            f"tokens in/out {r.input_tokens}/{r.output_tokens}\n"
            + "-" * 60
        )

    print("Bye.")


if __name__ == "__main__":
    main()