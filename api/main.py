"""FastAPI backend for the AI Analyst.

Run from the project root:
    uv run uvicorn api.main:app --reload
Then open http://localhost:8000/docs

Endpoints:
    GET  /health                 app + database status
    POST /ask                    full answer as one JSON response
    GET  /ask/stream?question=   live progress as Server-Sent Events, then the full answer
"""

import asyncio
import json
import math
import os
import time
from datetime import date, datetime
from decimal import Decimal

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import text

from agent.agent_graph import run_agent
from agent.db import engine
from agent.pipeline import PipelineResult
from api.schemas import AskRequest, AskResponse, HealthResponse, Timings

MAX_ROWS = 200
RATE_LIMIT = os.getenv("API_RATE_LIMIT", "10/minute")
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="AI Analyst API",
    description="Ask questions about the Olist e-commerce data in plain English.",
    version="0.1.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------- JSON conversion ----------

def to_json_value(v):
    """Database values -> JSON-safe values."""
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if v is pd.NaT:
        return None
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return v.isoformat()
    if hasattr(v, "item"):  # numpy scalars
        return to_json_value(v.item())
    return v


def to_response(result: PipelineResult, total_ms: float) -> AskResponse:
    columns, rows, row_count = [], [], 0
    if result.df is not None and not result.error:
        df = result.df
        row_count = len(df)
        columns = [str(c) for c in df.columns]
        rows = [[to_json_value(v) for v in row] for row in df.head(MAX_ROWS).itertuples(index=False, name=None)]

    return AskResponse(
        question=result.question,
        answer=result.answer,
        sql=result.safe_sql or result.sql or None,
        columns=columns,
        rows=rows,
        row_count=row_count,
        truncated=row_count > MAX_ROWS,
        chart=json.loads(result.chart_json) if result.chart_json else None,
        attempts=result.attempts,
        error=result.error,
        error_stage=result.error_stage,
        linked_tables=result.linked_tables,
        timings=Timings(
            link_ms=result.link_ms,
            llm_ms=result.llm_ms,
            db_ms=result.db_ms,
            total_ms=round(total_ms, 1),
        ),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )


# ---------- Endpoints ----------

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception:  # noqa: BLE001 - health check must never crash
        db_status = "unavailable"
    return HealthResponse(status="ok", database=db_status)


@app.post("/ask", response_model=AskResponse)
@limiter.limit(RATE_LIMIT)
async def ask(request: Request, body: AskRequest) -> AskResponse:
    """Run the agent in a worker thread (it is blocking) so the server stays responsive."""
    start = time.perf_counter()
    result = await run_in_threadpool(run_agent, body.question)
    return to_response(result, (time.perf_counter() - start) * 1000)


def _sse(event: str, data: dict) -> str:
    """One Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/ask/stream")
@limiter.limit(RATE_LIMIT)
async def ask_stream(
    request: Request,
    question: str = Query(..., min_length=3, max_length=500, description="Your question in plain English"),
) -> StreamingResponse:
    """Live progress: one 'step' event per agent step, then a 'result' event (same JSON as /ask).

    The agent runs in a worker thread; its on_step callback pushes events into a queue
    that this async generator reads and sends to the browser.
    """
    question = question.strip()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def on_step(step: str, detail: str) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ("step", {"step": step, "detail": detail}))

    async def worker() -> None:
        start = time.perf_counter()
        try:
            result = await run_in_threadpool(run_agent, question, on_step=on_step)
            response = to_response(result, (time.perf_counter() - start) * 1000)
            await queue.put(("result", response.model_dump(mode="json")))
        except Exception:  # noqa: BLE001 - report a clean error to the client
            await queue.put(("error", {"message": "Something went wrong while answering. Please try again."}))
        finally:
            await queue.put(None)  # end of stream

    task = asyncio.create_task(worker())

    async def events():
        try:
            yield _sse("start", {"question": question})
            while True:
                item = await queue.get()
                if item is None:
                    break
                kind, data = item
                yield _sse(kind, data)
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )