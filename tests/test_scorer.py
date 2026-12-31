"""Result comparison used by the eval."""

from datetime import date, datetime
from decimal import Decimal

import pandas as pd

from eval.scorer import compare_results


def df(**cols):
    return pd.DataFrame(cols)


def test_rounding_and_types_are_normalised():
    assert compare_results(df(round=[Decimal("6108492.27")]), df(total=[6108492.2700001]), False).correct
    assert compare_results(df(n=[96478]), df(count=[96478.0]), False).correct


def test_extra_predicted_columns_are_allowed():
    gold = df(category=["a", "b", "c"])
    pred = df(category=["a", "b", "c"], revenue=[3, 2, 1])
    assert compare_results(gold, pred, order_matters=True).correct


def test_order_matters_only_when_asked():
    gold = df(category=["a", "b", "c"])
    pred = df(category=["b", "a", "c"])
    assert not compare_results(gold, pred, order_matters=True).correct
    assert compare_results(gold, pred, order_matters=False).correct


def test_columns_can_be_in_any_order():
    gold = df(state=["SP", "RJ"], n=[10, 5])
    pred = df(n=[5, 10], state=["RJ", "SP"])
    assert compare_results(gold, pred, False).correct


def test_rows_must_line_up():
    gold = df(state=["SP", "RJ"], n=[10, 5])
    pred = df(state=["SP", "RJ"], n=[5, 10])
    assert not compare_results(gold, pred, False).correct


def test_month_strings_match_month_timestamps():
    gold = df(month=[datetime(2017, 1, 1), datetime(2017, 2, 1)], n=[5, 6])
    pred = df(month=["2017-01", "2017-02"], orders=[5, 6])
    assert compare_results(gold, pred, False).correct


def test_dates_match_midnight_timestamps():
    assert compare_results(df(d=[date(2018, 1, 1)]), df(d=[pd.Timestamp("2018-01-01 00:00:00")]), False).correct


def test_wrong_row_count_and_missing_columns_fail():
    assert "row_count" in compare_results(df(a=[1, 2]), df(a=[1]), False).reason
    assert "missing_columns" in compare_results(df(a=[1], b=[2]), df(a=[1]), False).reason


def test_both_empty_is_a_match():
    assert compare_results(df(a=[]), df(x=[]), False).correct
