"""Langfuse tracing helpers. Tracing is a no-op when keys are missing or
LANGFUSE_TRACING_ENABLED=false (tests, CI)."""

from langfuse import get_client, observe, propagate_attributes

__all__ = ["get_client", "observe", "propagate_attributes", "trace_summary"]


def trace_summary(result) -> dict:
    """Small, JSON-safe summary of a PipelineResult (no DataFrame)."""
    df = getattr(result, "df", None)
    return {
        "answer": result.answer,
        "sql": result.safe_sql or result.sql,
        "rows": None if df is None else len(df),
        "error": result.error,
        "error_stage": result.error_stage,
        "attempts": result.attempts,
        "linked_tables": result.linked_tables,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }