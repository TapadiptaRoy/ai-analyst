"""Question -> (schema linking) -> SQL -> guard -> database. Returns a result object."""

import time
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd
from openai import OpenAIError

from agent.db import QueryError, run_query
from agent.llm import LLMError, generate_sql
from agent.prompts import build_system_prompt
from agent.schema_linker import link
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
    linked_tables: list[str] = field(default_factory=list)
    attempts: int = 1                 # SQL attempts (the agent may retry)
    corrections: list[str] = field(default_factory=list)  # what triggered each retry
    answer: str = ""                  # plain-language answer for the user
    chart_json: str | None = None     # Plotly chart as JSON, or None
    input_tokens: int = 0
    output_tokens: int = 0
    link_ms: float = 0.0
    llm_ms: float = 0.0
    db_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None and self.df is not None


@lru_cache(maxsize=1)
def _layer() -> dict:
    return load_semantic_layer()


@lru_cache(maxsize=1)
def _allowed_tables() -> frozenset[str]:
    return frozenset(allowed_tables_from_layer(_layer()))


@lru_cache(maxsize=2)
def _full_prompt(use_semantic: bool) -> str:
    """Prompt with every table (cached): full semantic layer, or names only."""
    layer = _layer()
    context = format_for_prompt(layer) if use_semantic else format_schema_only(layer)
    return build_system_prompt(context)


def run_pipeline(question: str, use_semantic: bool = True, use_linking: bool = False) -> PipelineResult:
    result = PipelineResult(question=question)

    # 0. Build the prompt (per question when linking)
    if use_semantic and use_linking:
        start = time.perf_counter()
        linked = link(question)
        result.link_ms = round((time.perf_counter() - start) * 1000, 1)
        result.linked_tables = linked.tables
        system_prompt = build_system_prompt(format_for_prompt(_layer(), tables=linked.tables))
    else:
        system_prompt = _full_prompt(use_semantic)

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

    # 3. Guard (always checks against ALL known tables)
    try:
        result.safe_sql = validate_sql(result.sql, set(_allowed_tables()))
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