"""Pick and draw a chart for a result table, using simple rules (no LLM).

| The table looks like                               | Chart                         |
|----------------------------------------------------|-------------------------------|
| fewer than 2 rows                                  | none                          |
| a date/time column (or year, month, hour ...) + a number | line                    |
| a text column + a number, 2-30 rows                | bar (horizontal if long labels)|
| anything else                                      | none                          |
"""

from datetime import date, datetime
from decimal import Decimal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

MAX_BAR_ROWS = 30
TIME_WORDS = ("month", "date", "day", "week", "year", "quarter", "hour", "weekday", "time", "period")


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Database values often arrive as Decimal / date objects: turn them into numbers / datetimes."""
    out = df.copy()
    for col in out.columns:
        values = out[col].dropna()
        if values.empty or out[col].dtype != object:
            continue
        if all(isinstance(v, (Decimal, int, float)) and not isinstance(v, bool) for v in values):
            out[col] = pd.to_numeric(out[col], errors="coerce")
        elif all(isinstance(v, (date, datetime)) for v in values):
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _is_text(s: pd.Series) -> bool:
    return pd.api.types.is_string_dtype(s) or s.dtype == object


def _is_time_like(name: str, s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    return _is_numeric(s) and any(w in str(name).lower() for w in TIME_WORDS)


def _pretty(name: str) -> str:
    return str(name).replace("_", " ").strip().capitalize()


def make_chart(df: pd.DataFrame | None) -> go.Figure | None:
    if df is None or len(df) < 2 or df.shape[1] < 2:
        return None
    data = _prepare(df)
    cols = list(data.columns)

    # x axis: a time-like column first, otherwise a text column
    x = next((c for c in cols if _is_time_like(c, data[c])), None)
    kind = "line" if x is not None else None
    if x is None:
        x = next((c for c in cols if _is_text(data[c])), None)
        kind = "bar" if x is not None else None
    if x is None:
        return None

    # y axis: the first numeric column that is not the x axis
    y = next((c for c in cols if c != x and _is_numeric(data[c])), None)
    if y is None:
        return None

    title = f"{_pretty(y)} by {_pretty(x)}"
    labels = {x: _pretty(x), y: _pretty(y)}

    if kind == "line":
        data = data.sort_values(x)
        fig = px.line(data, x=x, y=y, markers=True, title=title, labels=labels)
    else:
        if len(data) > MAX_BAR_ROWS:
            return None
        data = data.assign(**{x: data[x].astype(str)})
        long_labels = data[x].str.len().max() > 15
        if long_labels:
            fig = px.bar(data, x=y, y=x, orientation="h", title=title, labels=labels)
            fig.update_yaxes(autorange="reversed")  # keep the table's order, top to bottom
        else:
            fig = px.bar(data, x=x, y=y, title=title, labels=labels)

    fig.update_layout(
        template="none",                    # no embedded theme (keeps the JSON small)
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EBF0F8")
    fig.update_yaxes(showgrid=True, gridcolor="#EBF0F8")
    return fig


def chart_json(df: pd.DataFrame | None) -> str | None:
    """Chart as Plotly JSON (for the API / React), or None."""
    fig = make_chart(df)
    return fig.to_json() if fig is not None else None