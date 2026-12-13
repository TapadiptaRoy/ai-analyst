"""Run validated SQL against Postgres as the read-only user."""

import time
from dataclasses import dataclass

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from agent.config import (
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PORT,
    QUERY_TIMEOUT_S,
    READONLY_PASSWORD,
    READONLY_USER,
)


class QueryError(Exception):
    """Raised when the database rejects or fails to run a query."""


@dataclass
class QueryResult:
    df: pd.DataFrame
    elapsed_ms: float


_url = URL.create(
    drivername="postgresql+psycopg",
    username=READONLY_USER,
    password=READONLY_PASSWORD,
    host=POSTGRES_HOST,
    port=POSTGRES_PORT,
    database=POSTGRES_DB,
)

# Backup safety settings applied to every connection,
# in addition to the ones set on the analyst_reader role.
engine = create_engine(
    _url,
    pool_pre_ping=True,
    connect_args={
        "options": (
            f"-c statement_timeout={QUERY_TIMEOUT_S * 1000} "
            "-c default_transaction_read_only=on"
        )
    },
)


def run_query(sql: str) -> QueryResult:
    """Run one validated SELECT and return the rows as a DataFrame."""
    start = time.perf_counter()
    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            df = pd.DataFrame(result.fetchall(), columns=list(result.keys()))
    except DBAPIError as e:
        # e.orig holds the database's own message (bad column, timeout, ...)
        message = str(e.orig).strip() if e.orig else str(e)
        raise QueryError(message) from e
    except SQLAlchemyError as e:
        raise QueryError(str(e)) from e

    elapsed_ms = (time.perf_counter() - start) * 1000
    return QueryResult(df=df, elapsed_ms=round(elapsed_ms, 1))


if __name__ == "__main__":
    ok = run_query("SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1 ORDER BY 2 DESC")
    print(ok.df, f"\n({ok.elapsed_ms} ms)\n")

    for bad in ["SELECT no_such_column FROM orders", "SELECT pg_sleep(15)"]:
        try:
            run_query(bad)
        except QueryError as e:
            print("QueryError:", str(e).splitlines()[0])