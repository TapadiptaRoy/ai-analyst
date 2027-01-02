"""Turn a result table into a short plain-language answer (one small LLM call)."""

from dataclasses import dataclass

import pandas as pd

from agent.config import OPENAI_MODEL
from agent.llm import client
from agent.prompts import business_context
from agent.tracing import observe

PREVIEW_ROWS = 20

ANSWER_SYSTEM_PROMPT_TEMPLATE = """\
You explain database query results to business users of {company} ({business}).

Rules:
- Use ONLY numbers and names that appear in the result table. Never invent, estimate or extrapolate.
- You may repeat details stated in the question itself (years, names, categories).
- 1 to 3 short sentences, plain business language. No SQL, no column names in snake_case.
- Money is in {currency_name}: write it as {currency_symbol} (e.g. {currency_symbol} 6.11M or {currency_symbol} 1,234.50).
- Mention important assumptions from the query explanation (e.g. canceled orders excluded, date range).
- If the table has more than 5 rows, summarise the pattern (highest, lowest, trend) instead of listing every row.
- If the table has more rows than shown, describe the top rows and say it is a preview.
- If the result is empty, say that no matching data was found.
"""


def answer_system_prompt() -> str:
    return ANSWER_SYSTEM_PROMPT_TEMPLATE.format(**business_context())


@dataclass
class Answer:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


def _table_preview(df: pd.DataFrame) -> str:
    shown = df.head(PREVIEW_ROWS)
    text = shown.to_string(index=False)
    if len(df) > PREVIEW_ROWS:
        text += f"\n... ({len(df)} rows in total; first {PREVIEW_ROWS} shown)"
    return text

@observe(name="write_answer", capture_input=False)
def write_answer(question: str, df: pd.DataFrame | None, explanation: str = "") -> Answer:
    if df is None:
        return Answer(text="")
    if df.empty:
        return Answer(text="No matching data was found for this question.")

    user_message = (
        f"Question: {question}\n\n"
        f"How the query answered it: {explanation or 'n/a'}\n\n"
        f"Result table ({len(df)} rows):\n{_table_preview(df)}"
    )
    response = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": answer_system_prompt()},
            {"role": "user", "content": user_message},
        ],
    )
    usage = response.usage
    return Answer(
        text=(response.output_text or "").strip(),
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
    )