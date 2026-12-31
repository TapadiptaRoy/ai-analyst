"""Rule-based chart choice."""

import json
from datetime import date, datetime
from decimal import Decimal

import pandas as pd

from agent.charts import chart_json, make_chart


def kind(df):
    fig = make_chart(df)
    if fig is None:
        return None
    trace = fig.data[0]
    return f"{trace.type}-h" if getattr(trace, "orientation", None) == "h" else trace.type


def test_single_value_has_no_chart():
    assert kind(pd.DataFrame({"total": [Decimal("6108492.27")]})) is None


def test_dates_give_a_line_chart():
    df = pd.DataFrame({"month": [datetime(2018, 1, 1), datetime(2018, 2, 1)], "revenue": [Decimal("1.5"), Decimal("2.5")]})
    assert kind(df) == "scatter"  # plotly line charts are scatter traces with lines


def test_date_objects_and_year_numbers_give_line_charts():
    assert kind(pd.DataFrame({"month": [date(2018, 1, 1), date(2018, 2, 1)], "orders": [5, 6]})) == "scatter"
    assert kind(pd.DataFrame({"year": [2016, 2017, 2018], "orders": [329, 45101, 54011]})) == "scatter"


def test_categories_give_a_bar_chart():
    assert kind(pd.DataFrame({"order_status": ["delivered", "shipped"], "n": [96478, 1107]})) == "bar"


def test_long_labels_give_a_horizontal_bar_chart():
    df = pd.DataFrame({"category": ["health_beauty", "computers_accessories"], "revenue": [1.2, 0.9]})
    assert kind(df) == "bar-h"


def test_no_chart_for_ids_only_too_many_bars_or_no_numbers():
    assert kind(pd.DataFrame({"seller_id": ["a", "b", "c"]})) is None
    assert kind(pd.DataFrame({"city": [f"c{i}" for i in range(40)], "n": range(40)})) is None
    assert kind(pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]})) is None


def test_chart_json_is_small_and_valid():
    out = chart_json(pd.DataFrame({"month": [date(2018, m, 1) for m in range(1, 10)], "revenue": range(9)}))
    fig = json.loads(out)
    assert "data" in fig and "layout" in fig
    assert len(out) < 5000  # no embedded theme
