"""Request and response shapes for the API."""

from typing import Any

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["What was the total revenue in 2017?"])

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("Question is too short.")
        return v


class Timings(BaseModel):
    link_ms: float = 0.0
    llm_ms: float = 0.0
    db_ms: float = 0.0
    total_ms: float = 0.0


class AskResponse(BaseModel):
    question: str
    answer: str
    sql: str | None = None
    columns: list[str] = []
    rows: list[list[Any]] = []          # at most MAX_ROWS rows
    row_count: int = 0                  # total rows in the result (may be more than returned)
    truncated: bool = False
    chart: dict[str, Any] | None = None # Plotly figure (data + layout)
    attempts: int = 0
    error: str | None = None
    error_stage: str | None = None      # "no_answer" | "guard" | "db" | "llm" | None
    linked_tables: list[str] = []
    timings: Timings = Timings()
    input_tokens: int = 0
    output_tokens: int = 0


class HealthResponse(BaseModel):
    status: str
    database: str