"""Single LLM call: question -> SQL (structured output)."""

from langfuse.openai import OpenAI
from pydantic import BaseModel

from agent.config import OPENAI_API_KEY, OPENAI_MODEL

client = OpenAI(api_key=OPENAI_API_KEY, timeout=60, max_retries=2)


class SQLResult(BaseModel):
    sql: str
    explanation: str


class LLMResponse(BaseModel):
    result: SQLResult
    model: str
    input_tokens: int
    output_tokens: int


class LLMError(Exception):
    """Raised when the model returns no usable output."""


def generate_sql(question: str, system_prompt: str) -> LLMResponse:
    """Ask the model for a SQL query that answers the question."""
    response = client.responses.parse(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        text_format=SQLResult,
    )

    parsed = response.output_parsed
    if parsed is None:
        raise LLMError("Model returned no structured output (possible refusal or failure).")

    usage = response.usage
    return LLMResponse(
        result=parsed,
        model=response.model,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
    )


if __name__ == "__main__":
    from agent.prompts import build_system_prompt
    from agent.semantic import format_for_prompt, load_semantic_layer

    prompt = build_system_prompt(format_for_prompt(load_semantic_layer()))
    out = generate_sql("What was the total revenue in 2017?", prompt)

    print("SQL:\n", out.result.sql)
    print("\nExplanation:\n", out.result.explanation)
    print(f"\nModel: {out.model} | tokens in/out: {out.input_tokens}/{out.output_tokens}")