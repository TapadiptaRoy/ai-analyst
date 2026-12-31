"""Self-correction routing, with a fake LLM and a fake database (no API calls)."""

from dataclasses import dataclass

import pandas as pd
import pytest

import agent.agent_graph as ag
from agent.db import QueryError
from agent.sql_guard import UnsafeSQLError


@dataclass
class _SQL:
    sql: str
    explanation: str = "explanation"


@dataclass
class _LLMOut:
    result: _SQL
    input_tokens: int = 100
    output_tokens: int = 10


@dataclass
class _Query:
    df: pd.DataFrame
    elapsed_ms: float = 1.0


@pytest.fixture
def fake_agent(monkeypatch):
    """Returns a function that runs the agent with a scripted list of SQL answers.

    The fake SQL text decides what happens:
      BAD   -> rejected by the guard
      DBERR -> database error
      EMPTY -> 0 rows
      NEG   -> negative revenue
      other -> one row with value 42
    """
    script: list[str] = []
    messages: list[str] = []

    def fake_generate(user_message, system_prompt):
        messages.append(user_message)
        return _LLMOut(_SQL(script.pop(0)))

    def fake_validate(sql, allowed):
        if "BAD" in sql:
            raise UnsafeSQLError("SQL could not be parsed")
        return sql

    def fake_run(sql):
        if "DBERR" in sql:
            raise QueryError('column "x" does not exist')
        if "EMPTY" in sql:
            return _Query(pd.DataFrame({"n": []}))
        if "NEG" in sql:
            return _Query(pd.DataFrame({"revenue": [-5]}))
        return _Query(pd.DataFrame({"n": [42]}))

    monkeypatch.setattr(ag, "generate_sql", fake_generate)
    monkeypatch.setattr(ag, "validate_sql", fake_validate)
    monkeypatch.setattr(ag, "run_query", fake_run)
    monkeypatch.setattr(ag, "_full_prompt", lambda use_semantic: "PROMPT")
    monkeypatch.setattr(ag, "_allowed_tables", lambda: frozenset())

    def run(sqls, **kwargs):
        script[:] = list(sqls)
        messages.clear()
        result = ag.run_agent("How many orders?", use_linking=False, with_answer=False, **kwargs)
        return result, list(messages), len(script)

    return run


def value(result):
    if result.df is None:
        return None
    return result.df.iloc[0, 0] if len(result.df) else "empty"


def test_correct_first_time(fake_agent):
    r, _, left = fake_agent(["SELECT 1"])
    assert (r.attempts, r.error, value(r), left) == (1, None, 42, 0)


@pytest.mark.parametrize("first", ["BAD", "DBERR", "EMPTY", "NEG"])
def test_errors_and_suspicious_results_are_fixed(fake_agent, first):
    r, _, _ = fake_agent([first, "SELECT 1"])
    assert r.attempts == 2
    assert r.error is None and value(r) == 42
    assert len(r.corrections) == 1


def test_fix_message_contains_previous_sql_and_error(fake_agent):
    _, messages, _ = fake_agent(["DBERR", "SELECT 1"])
    assert "DBERR" in messages[1] and "does not exist" in messages[1]


def test_gives_up_after_max_attempts(fake_agent):
    r, _, _ = fake_agent(["BAD", "DBERR", "BAD"])
    assert r.attempts == ag.MAX_ATTEMPTS
    assert r.error_stage == "guard" and r.df is None


def test_suspicious_result_is_retried_only_once(fake_agent):
    r, _, _ = fake_agent(["EMPTY", "EMPTY"])
    assert r.attempts == 2 and r.error is None and value(r) == "empty"


def test_keeps_earlier_good_result_if_retries_fail(fake_agent):
    r, _, _ = fake_agent(["EMPTY", "BAD", "DBERR"])
    assert r.error is None and value(r) == "empty"


def test_refusal_stops_immediately(fake_agent):
    r, _, _ = fake_agent([""])
    assert r.error_stage == "no_answer" and r.attempts == 1


def test_on_step_reports_every_step(fake_agent):
    steps = []
    fake_agent(["DBERR", "SELECT 1"], on_step=lambda s, d: steps.append(s))
    assert steps == ["link", "generate", "guard", "execute", "generate", "guard", "execute", "check"]
