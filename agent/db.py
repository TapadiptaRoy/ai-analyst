"""Read-only database access for the agent.

Connects as the read-only user (READONLY_USER) with two extra safety settings
on every connection: a statement timeout and read-only transactions.
On Neon, POSTGRES_SSLMODE=require adds an encrypted (SSL) connection.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import SQLAlchemyError

from agent.config import (
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PORT,
    QUERY_TIMEOUT_S,
    READONLY_PASSWORD,
    READONLY_USER,
    ssl_connect_args,
)


class QueryError(Exception):
    """Raised when the database rejects or fails to run a query."""


@dataclass
class QueryResult:
    df: pd.DataFrame
    elapsed_ms: float


def _make_engine() -> Engine:
    """Build the read-only engine. No connection is opened until the first query."""
    url = URL.create(
        drivername="postgresql+psycopg",
        username=READONLY_USER,
        password=READONLY_PASSWORD,
        host=POSTGRES_HOST,
        port=int(POSTGRES_PORT),
        database=POSTGRES_DB,
    )
    timeout_ms = int(QUERY_TIMEOUT_S * 1000)
    return create_engine(
        url,
        pool_pre_ping=True,  # re-check connections (Neon closes idle ones)
        connect_args={
            "options": (
                f"-c statement_timeout={timeout_ms} "
                "-c default_transaction_read_only=on"
            ),
            **ssl_connect_args(),  # {"sslmode": "require"} on Neon, {} locally
        },
    )


# Shared engine: other modules (e.g. schema_linker) import this name.
engine = _make_engine()


def run_query(sql: str) -> QueryResult:
    """Run one (already validated) SELECT and return the rows as a DataFrame."""
    start = time.perf_counter()
    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            df = pd.DataFrame(result.fetchall(), columns=list(result.keys()))
    except SQLAlchemyError as e:
        # Keep only the first line of the DB error: short and readable for the LLM.
        message = str(getattr(e, "orig", e)).strip().splitlines()[0]
        raise QueryError(message) from e
    elapsed_ms = (time.perf_counter() - start) * 1000
    return QueryResult(df=df, elapsed_ms=round(elapsed_ms, 1))