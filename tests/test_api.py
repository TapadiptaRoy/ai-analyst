"""API endpoints, with a fake agent and a fake database."""

from decimal import Decimal

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as main
from agent.pipeline import PipelineResult


class _FakeConn:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query):
        return None


class _FakeEngine:
    def connect(self):
        return _FakeConn()


def fake_run_agent(question, use_linking=True, with_answer=True, on_step=None):
    if on_step:
        on_step("link", "orders")
        on_step("execute", "2 rows")
    if "weather" in question:
        return PipelineResult(question=question, error="No weather data.", error_stage="no_answer",
                              answer="No weather data.")
    df = pd.DataFrame({"state": ["SP", "RJ"], "revenue": [Decimal("10.50"), Decimal("5.25")]})
    return PipelineResult(question=question, safe_sql="SELECT 1", df=df, answer="SP leads.")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    monkeypatch.setattr(main, "engine", _FakeEngine())
    return TestClient(main.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "database": "ok"}


def test_ask_returns_answer_and_json_safe_rows(client):
    data = client.post("/ask", json={"question": "revenue by state"}).json()
    assert data["answer"] == "SP leads."
    assert data["columns"] == ["state", "revenue"]
    assert data["rows"] == [["SP", 10.5], ["RJ", 5.25]]  # Decimal -> float
    assert data["error"] is None


def test_refusal_is_a_normal_response(client):
    r = client.post("/ask", json={"question": "what's the weather"})
    assert r.status_code == 200 and r.json()["error_stage"] == "no_answer" and r.json()["rows"] == []


@pytest.mark.parametrize("question", ["", "  a ", "x" * 501])
def test_invalid_questions_are_rejected(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_stream_sends_steps_then_result(client):
    with client.stream("GET", "/ask/stream", params={"question": "revenue by state"}) as r:
        body = "".join(r.iter_text())
    events = [block.split("\n")[0] for block in body.strip().split("\n\n")]
    assert events == ["event: start", "event: step", "event: step", "event: result"]
