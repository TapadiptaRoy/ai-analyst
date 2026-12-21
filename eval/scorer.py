"""Compare the pipeline's result with the gold result (execution accuracy).

Rules:
- Unanswerable questions are correct only if the pipeline refused (no_answer).
- Values are normalised before comparing: numbers rounded to 2 decimals,
  dates/timestamps as ISO strings ('2017-03' becomes '2017-03-01'), NULL/NaN as None.
- Columns are matched by VALUES, not names. The prediction may have extra columns.
- Row order is ignored unless the question has order_matters: true.
- Rows are compared as multisets, so duplicates matter.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from itertools import permutations

import pandas as pd

from agent.db import QueryError, run_query
from agent.pipeline import PipelineResult


@dataclass
class Score:
    correct: bool
    reason: str


# ---------- Normalisation ----------

_MONTH = re.compile(r"^\d{4}-\d{2}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$")


def _norm_datetime(dt: datetime) -> str:
    if dt.hour == dt.minute == dt.second == dt.microsecond == 0:
        return dt.date().isoformat()
    return dt.replace(microsecond=0).isoformat()


def normalise_value(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if v is pd.NaT:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float, Decimal)) or hasattr(v, "item"):  # numpy scalars have .item()
        try:
            num = float(v)
        except (TypeError, ValueError):
            return str(v)
        if math.isnan(num):
            return None
        num = round(num, 2)
        return 0.0 if num == 0 else num
    if isinstance(v, pd.Timestamp):
        return _norm_datetime(v.to_pydatetime())
    if isinstance(v, datetime):
        return _norm_datetime(v)
    if isinstance(v, date):
        return v.isoformat()
    s = str(v).strip()
    if _MONTH.match(s):
        return s + "-01"
    if _DATE.match(s):
        return s
    if _DATETIME.match(s):
        try:
            return _norm_datetime(datetime.fromisoformat(s.replace(" ", "T")))
        except ValueError:
            return s
    return s


def normalise_df(df: pd.DataFrame) -> list[tuple]:
    return [tuple(normalise_value(v) for v in row) for row in df.itertuples(index=False, name=None)]


# ---------- Comparison ----------

def _col(rows: list[tuple], j: int) -> list:
    return [r[j] for r in rows]


def _same_column(a: list, b: list, order_matters: bool) -> bool:
    return a == b if order_matters else Counter(a) == Counter(b)


def compare_results(gold_df: pd.DataFrame, pred_df: pd.DataFrame, order_matters: bool) -> Score:
    gold = normalise_df(gold_df)
    pred = normalise_df(pred_df)

    if len(gold) != len(pred):
        return Score(False, f"row_count_mismatch (gold {len(gold)}, pred {len(pred)})")
    if not gold:
        return Score(True, "match (both empty)")

    k, m = len(gold[0]), len(pred[0])
    if m < k:
        return Score(False, f"missing_columns (gold {k}, pred {m})")

    # For each gold column, the predicted columns with the same values
    candidates = []
    for j in range(k):
        g = _col(gold, j)
        cands = [c for c in range(m) if _same_column(g, _col(pred, c), order_matters)]
        if not cands:
            return Score(False, f"wrong_result (gold column {j + 1} not found)")
        candidates.append(cands)

    # Try mappings (gold column -> distinct predicted column); rows must line up
    for mapping in permutations(range(m), k):
        if not all(mapping[j] in candidates[j] for j in range(k)):
            continue
        projected = [tuple(r[c] for c in mapping) for r in pred]
        if order_matters:
            if projected == gold:
                return Score(True, "match")
        elif Counter(projected) == Counter(gold):
            return Score(True, "match")

    return Score(False, "wrong_result (columns match separately but rows do not line up)")


# ---------- Public ----------

def score(question: dict, result: PipelineResult) -> Score:
    expects_answer = question["expected"] == "result"

    if not expects_answer:
        if result.error_stage == "no_answer":
            return Score(True, "correctly_refused")
        if result.error:
            return Score(False, f"error:{result.error_stage}")
        return Score(False, "should_refuse")

    if result.error_stage == "no_answer":
        return Score(False, "refused")
    if result.error or result.df is None:
        return Score(False, f"error:{result.error_stage}")

    try:
        gold_df = run_query(question["gold_sql"]).df
    except QueryError as e:
        return Score(False, f"gold_error: {str(e).splitlines()[0]}")

    return compare_results(gold_df, result.df, bool(question.get("order_matters")))