"""Question -> SQL -> guard -> database. No printing; returns a result object."""

import time
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from openai import OpenAIError

from agent.db import QueryError, run_query
from agent.llm import LLMError, generate_sql
from agent.prompts import build_system_prompt
from agent.semantic import format_for_prompt, format_schema_only, load_semantic_layer
from agent.sql_guard import UnsafeSQLError, allowed_tables_from_layer, validate_sql


@dataclass
class PipelineResult:
    question: str
    sql: str = ""                 # SQL as written by the LLM
    safe_sql: str = ""            # SQL after the guard (what actually ran)
    explanation: str = ""
    df: pd.DataFrame | None = None
    error: str | None = None
    error_stage: str | None = None  # "llm" | "no_answer" | "guard" | "db"
    input_tokens: int = 0
    output_tokens: int = 0
    llm_ms: float = 0.0
    db_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None and self.df is not None


@lru_cache(maxsize=2)
def _context(use_semantic: bool = True) -> tuple[str, frozenset[str]]:
    """Load the semantic layer once per mode and reuse it for every question.

    use_semantic=False gives the model table and column names only (for the ablation run).
    """
    layer = load_semantic_layer()
    context_text = format_for_prompt(layer) if use_semantic else format_schema_only(layer)
    prompt = build_system_prompt(context_text)
    return prompt, frozenset(allowed_tables_from_layer(layer))


def run_pipeline(question: str, use_semantic: bool = True) -> PipelineResult:
    result = PipelineResult(question=question)
    system_prompt, allowed_tables = _context(use_semantic)

    # 1. LLM: question -> SQL
    start = time.perf_counter()
    try:
        llm = generate_sql(question, system_prompt)
    except (LLMError, OpenAIError) as e:
        result.error, result.error_stage = str(e), "llm"
        return result
    result.llm_ms = round((time.perf_counter() - start) * 1000, 1)
    result.sql = llm.result.sql
    result.explanation = llm.result.explanation
    result.input_tokens = llm.input_tokens
    result.output_tokens = llm.output_tokens

    # 2. The model said it cannot answer
    if not result.sql.strip():
        result.error, result.error_stage = result.explanation or "Model returned no SQL.", "no_answer"
        return result

    # 3. Guard
    try:
        result.safe_sql = validate_sql(result.sql, set(allowed_tables))
    except UnsafeSQLError as e:
        result.error, result.error_stage = str(e), "guard"
        return result

    # 4. Database
    try:
        q = run_query(result.safe_sql)
    except QueryError as e:
        result.error, result.error_stage = str(e), "db"
        return result
    result.df = q.df
    result.db_ms = q.elapsed_ms
    return result