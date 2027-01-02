"""Ask questions in the terminal: uv run python -m agent.cli

Uses the self-correcting agent. Charts are saved to outputs/chart_<n>.html (open them in a browser).
"""

from pathlib import Path

import pandas as pd
import plotly.io as pio

from agent.agent_graph import run_agent
from agent.config import ROOT
from agent.tracing import get_client  # tracing

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

PREVIEW_ROWS = 15
OUTPUT_DIR = ROOT / "outputs"


def save_chart(chart_json: str, n: int) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"chart_{n}.html"
    pio.from_json(chart_json).write_html(path, include_plotlyjs="cdn")
    return path


def main() -> None:
    print("AI Analyst. Type 'exit' to quit.\n")
    n = 0
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        n += 1
        r = run_agent(question)

        print(f"\nAnswer: {r.answer}")

        if r.df is not None and not r.error:
            print(f"\nData ({len(r.df):,} rows):")
            print(r.df.head(PREVIEW_ROWS).to_string(index=False))
            if len(r.df) > PREVIEW_ROWS:
                print(f"... {len(r.df) - PREVIEW_ROWS} more rows")

        if r.chart_json:
            print(f"\nChart saved: {save_chart(r.chart_json, n)}")

        if r.safe_sql or r.sql:
            print("\nSQL:\n" + (r.safe_sql or r.sql))

        retries = f" | retries {r.attempts - 1}" if r.attempts > 1 else ""
        print(
            f"\nLLM {r.llm_ms:.0f} ms | DB {r.db_ms:.0f} ms | "
            f"tokens in/out {r.input_tokens}/{r.output_tokens}{retries}\n"
            + "-" * 60
        )

    print("Bye.")


if __name__ == "__main__":
    try:
        main()
    finally:
        get_client().flush()  # tracing: send any remaining traces before exiting