"""Self-correcting text-to-SQL agent (LangGraph).

    START -> link -> generate -> guard -> execute -> check -> END
                        ^          |         |         |
                        +-- fix <--+---------+---------+   (max MAX_ATTEMPTS SQL attempts)

The LLM is called again ONLY when there is a real signal:
  - the guard rejected the SQL
  - the database returned an error
  - the result looks suspicious (cheap checks in code, at most once)

run_agent() returns the same PipelineResult as run_pipeline(), so the CLI and eval work unchanged.
Each run_agent() call is one Langfuse trace ("ask"); every node is a child span.
"""

import time
from collections.abc import Callable
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from openai import OpenAIError

from agent.answer import write_answer
from agent.charts import chart_json
from agent.db import QueryError, run_query
from agent.llm import LLMError, generate_sql
from agent.pipeline import PipelineResult, _allowed_tables, _full_prompt, _layer
from agent.prompts import build_system_prompt
from agent.schema_linker import link
from agent.semantic import format_for_prompt
from agent.sql_guard import UnsafeSQLError, validate_sql
from agent.tracing import get_client, observe, propagate_attributes, trace_summary  # tracing

MAX_ATTEMPTS = 3        # SQL attempts in total (1 first try + 2 fixes)
MAX_CHECK_RETRIES = 1   # retries triggered by a suspicious (but valid) result

MONEY_WORDS = ("revenue", "price", "value", "amount", "paid", "sales", "gmv", "freight", "aov")


class AgentState(TypedDict, total=False):
    # input
    question: str
    use_linking: bool
    # context
    linked_tables: list[str]
    system_prompt: str
    # current attempt
    sql: str
    explanation: str
    safe_sql: str
    df: pd.DataFrame | None
    error: str | None
    error_stage: str | None
    # correction loop
    attempts: int
    check_retries: int
    feedback: str | None
    corrections: list[str]          # what triggered each retry ("guard: ...", "db: ...", "check: ...")
    last_good: dict | None          # last result that ran fine, kept in case a retry fails
    # bookkeeping
    input_tokens: int
    output_tokens: int
    link_ms: float
    llm_ms: float
    db_ms: float


# ---------- Nodes ----------
# capture_input/output=False: the state holds DataFrames, which we don't send to Langfuse.

@observe(name="link", capture_input=False, capture_output=False)  # tracing
def link_node(state: AgentState) -> dict:
    if not state.get("use_linking"):
        return {"system_prompt": _full_prompt(True), "linked_tables": []}
    start = time.perf_counter()
    linked = link(state["question"])
    prompt = build_system_prompt(format_for_prompt(_layer(), tables=linked.tables))
    return {
        "system_prompt": prompt,
        "linked_tables": linked.tables,
        "link_ms": round((time.perf_counter() - start) * 1000, 1),
    }


def _user_message(state: AgentState) -> str:
    """First attempt: just the question. A fix: question + previous SQL + what went wrong."""
    if not state.get("feedback"):
        return state["question"]
    return (
        f"Question: {state['question']}\n\n"
        f"Your previous SQL:\n{state.get('sql', '')}\n\n"
        f"Problem: {state['feedback']}\n\n"
        "Write a corrected query that answers the question. "
        "If the previous result was actually correct, return the same query."
    )


@observe(name="generate_sql", capture_input=False, capture_output=False)  # tracing
def generate_node(state: AgentState) -> dict:
    start = time.perf_counter()
    try:
        out = generate_sql(_user_message(state), state["system_prompt"])
    except (LLMError, OpenAIError) as e:
        return {"error": str(e), "error_stage": "llm"}

    update = {
        "attempts": state.get("attempts", 0) + 1,
        "sql": out.result.sql,
        "explanation": out.result.explanation,
        "input_tokens": state.get("input_tokens", 0) + out.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + out.output_tokens,
        "llm_ms": state.get("llm_ms", 0.0) + round((time.perf_counter() - start) * 1000, 1),
        "error": None,
        "error_stage": None,
        "df": None,
        "safe_sql": "",
    }
    if not out.result.sql.strip():
        update["error"] = out.result.explanation or "Model returned no SQL."
        update["error_stage"] = "no_answer"
    return update


@observe(name="guard", capture_input=False, capture_output=False)  # tracing
def guard_node(state: AgentState) -> dict:
    try:
        return {"safe_sql": validate_sql(state["sql"], set(_allowed_tables()))}
    except UnsafeSQLError as e:
        msg = str(e)
        return {
            "error": msg,
            "error_stage": "guard",
            "feedback": f"The SQL was rejected by the safety check: {msg}",
            "corrections": state.get("corrections", []) + [f"guard: {msg}"],
        }


@observe(name="execute", capture_input=False, capture_output=False)  # tracing
def execute_node(state: AgentState) -> dict:
    try:
        q = run_query(state["safe_sql"])
    except QueryError as e:
        msg = str(e).splitlines()[0]
        return {
            "error": msg,
            "error_stage": "db",
            "feedback": f"The database returned an error: {msg}",
            "corrections": state.get("corrections", []) + [f"db: {msg}"],
        }
    return {
        "df": q.df,
        "db_ms": state.get("db_ms", 0.0) + q.elapsed_ms,
        "last_good": {"df": q.df, "sql": state["sql"], "safe_sql": state["safe_sql"],
                      "explanation": state.get("explanation", "")},
    }


def suspicious_reason(df: pd.DataFrame) -> str | None:
    """Cheap sanity checks on a result. Returns a reason, or None if it looks fine."""
    if df is None or df.empty:
        return ("The query returned 0 rows. Check the filters: dates must fall within 2016-09 to 2018-10, "
                "status values are lowercase (e.g. 'delivered'), and category names may be Portuguese.")
    if df.isna().all().all():
        return "Every value in the result is NULL. A filter probably matched nothing, or a join dropped all rows."
    for col in df.columns:
        if any(w in str(col).lower() for w in MONEY_WORDS):
            values = pd.to_numeric(df[col], errors="coerce")
            if (values < 0).any():
                return f"Column '{col}' contains negative money values, which should not happen in this data."
    return None


@observe(name="check", capture_input=False, capture_output=False)  # tracing
def check_node(state: AgentState) -> dict:
    reason = suspicious_reason(state.get("df"))
    if reason is None:
        return {"feedback": None}
    return {
        "feedback": f"The query ran, but the result looks wrong. {reason}",
        "check_retries": state.get("check_retries", 0) + 1,
        "corrections": state.get("corrections", []) + [f"check: {reason}"],
    }


# ---------- Routers (conditional edges) ----------

def after_generate(state: AgentState) -> str:
    return END if state.get("error") else "guard"


def _retry_or_end(state: AgentState) -> str:
    return "generate" if state.get("attempts", 0) < MAX_ATTEMPTS else END


def after_guard(state: AgentState) -> str:
    return _retry_or_end(state) if state.get("error") else "execute"


def after_execute(state: AgentState) -> str:
    return _retry_or_end(state) if state.get("error") else "check"


def after_check(state: AgentState) -> str:
    suspicious = state.get("feedback") is not None
    if suspicious and state.get("check_retries", 0) <= MAX_CHECK_RETRIES:
        return _retry_or_end(state)
    return END


# ---------- Graph ----------

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("link", link_node)
    g.add_node("generate", generate_node)
    g.add_node("guard", guard_node)
    g.add_node("execute", execute_node)
    g.add_node("check", check_node)

    g.add_edge(START, "link")
    g.add_edge("link", "generate")
    g.add_conditional_edges("generate", after_generate, ["guard", END])
    g.add_conditional_edges("guard", after_guard, ["generate", "execute", END])
    g.add_conditional_edges("execute", after_execute, ["generate", "check", END])
    g.add_conditional_edges("check", after_check, ["generate", END])
    return g.compile()


_APP = None


def _app():
    global _APP
    if _APP is None:
        _APP = build_graph()
    return _APP


# ---------- Public ----------

def _step_detail(node: str, update: dict, state: dict) -> str:
    """Short human-readable description of a finished step (for live progress)."""
    if node == "link":
        tables = update.get("linked_tables") or []
        return "using all tables" if not tables else ", ".join(tables)
    if node == "generate":
        if update.get("error_stage") == "no_answer":
            return "the question can't be answered from this data"
        if update.get("error"):
            return "LLM error"
        return f"attempt {update.get('attempts', state.get('attempts', 1))}"
    if node == "guard":
        return f"rejected: {update['error']}" if update.get("error") else "passed"
    if node == "execute":
        if update.get("error"):
            return f"database error: {update['error']}"
        df = update.get("df")
        return f"{0 if df is None else len(df)} rows"
    if node == "check":
        return "result looks fine" if update.get("feedback") is None else "result looks suspicious, retrying"
    return ""


def _run_agent_inner(  # tracing: was run_agent; body unchanged
    question: str,
    use_linking: bool = True,
    with_answer: bool = True,
    on_step: Callable[[str, str], None] | None = None,
) -> PipelineResult:
    """Run the agent.

    with_answer=False skips the answer text and chart (used by the SQL eval to save cost).
    on_step(step, detail) is called after every step, for live progress (used by the streaming API).
    """
    initial = {"question": question, "use_linking": use_linking}
    state: dict = dict(initial)
    for chunk in _app().stream(initial, stream_mode="updates"):
        for node, update in chunk.items():
            update = update or {}
            state.update(update)
            if on_step:
                on_step(node, _step_detail(node, update, state))

    # A retry failed, but an earlier attempt ran fine: return that earlier result
    last_good = state.get("last_good")
    if state.get("error") and last_good:
        state.update(last_good)
        state["error"] = state["error_stage"] = None

    result = PipelineResult(
        question=question,
        sql=state.get("sql", ""),
        safe_sql=state.get("safe_sql", ""),
        explanation=state.get("explanation", ""),
        df=state.get("df"),
        error=state.get("error"),
        error_stage=state.get("error_stage"),
        linked_tables=state.get("linked_tables", []),
        input_tokens=state.get("input_tokens", 0),
        output_tokens=state.get("output_tokens", 0),
        link_ms=state.get("link_ms", 0.0),
        llm_ms=state.get("llm_ms", 0.0),
        db_ms=state.get("db_ms", 0.0),
        attempts=state.get("attempts", 0),
        corrections=state.get("corrections", []),
    )

    if with_answer:
        if on_step and not result.error:
            on_step("answer", "writing the answer")
        _add_answer_and_chart(result)
    return result


@observe(name="ask", capture_input=False, capture_output=False)  # tracing
def run_agent(
    question: str,
    use_linking: bool = True,
    with_answer: bool = True,
    on_step: Callable[[str, str], None] | None = None,
) -> PipelineResult:
    """Traced entry point: one Langfuse trace per question. Same arguments and result as before."""
    with propagate_attributes(
        trace_name="ask",
        tags=["agent"],
        metadata={"use_linking": str(use_linking)},
    ):
        result = _run_agent_inner(
            question, use_linking=use_linking, with_answer=with_answer, on_step=on_step
        )
    summary = trace_summary(result)
    get_client().update_current_span(
        input={"question": question},
        output={"answer": summary["answer"], "sql": summary["sql"]},
        metadata=summary,
    )
    return result


def _add_answer_and_chart(result: PipelineResult) -> None:
    """Plain-language answer (1 small LLM call) + rule-based chart (no LLM)."""
    if result.error:
        # refused or failed: explain instead of answering
        if result.error_stage == "no_answer":
            result.answer = result.error
        else:
            result.answer = "I couldn't answer this reliably. The last query failed with: " + result.error.splitlines()[0]
        return
    try:
        ans = write_answer(result.question, result.df, result.explanation)
        result.answer = ans.text
        result.input_tokens += ans.input_tokens
        result.output_tokens += ans.output_tokens
    except (LLMError, OpenAIError) as e:
        result.answer = f"(Answer text unavailable: {e})"
    result.chart_json = chart_json(result.df)


if __name__ == "__main__":
    for q in [
        "What was the total revenue in 2017?",
        "What was the monthly revenue in 2018?",
        "Top 5 product categories by revenue",
        "How many orders were placed in March 2020?",
    ]:
        r = run_agent(q)
        print(f"\nQ: {q}")
        print(f"   answer:   {r.answer}")
        print(f"   attempts: {r.attempts}   chart: {'yes' if r.chart_json else 'no'}")
    get_client().flush()  # tracing: send traces before the script exits