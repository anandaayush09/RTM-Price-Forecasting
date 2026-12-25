"""When the inputs of the day-ahead forecast are published, and that none is used before that."""

import re
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from rtm_forecast.config import FeatureParams, load_feature_params
from rtm_forecast.window_features import (
    DEADLINE_HOUR,
    SOURCES,
    build_window_features,
    input_availability,
    published_hour,
    window_feature_groups,
)
from test_window_features import FIRST, _window

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def feature_params() -> FeatureParams:
    return load_feature_params(ROOT / "params.yaml")


def test_every_input_group_is_listed_and_published_before_bidding(
    feature_params: FeatureParams,
) -> None:
    groups = window_feature_groups(feature_params)
    table = input_availability(feature_params)
    assert set(table) == set(groups)
    for name, (source, lag) in table.items():
        assert published_hour(source, lag) <= DEADLINE_HOUR, name
        # A column name that carries a lag must not be newer than the group's declared lag.
        lags = [int(d) for c in groups[name] for d in re.findall(r"_lag(\d+)d", c)]
        assert all(d >= lag for d in lags), name


def test_the_day_before_is_too_late_for_the_daily_report() -> None:
    assert published_hour("grid_report", 1) > DEADLINE_HOUR
    assert published_hour("grid_report", 2) <= DEADLINE_HOUR
    assert set(SOURCES) >= {"calendar", "dam", "rtm", "grid_report"}


@pytest.mark.parametrize(("days_before", "changes"), [(1, False), (2, True)])
def test_sheet_values_of_the_last_day_do_not_reach_the_forecast(
    feature_params: FeatureParams, days_before: int, changes: bool
) -> None:
    holidays: frozenset[date] = frozenset()
    window = _window()
    day = pd.Timestamp(FIRST) + pd.Timedelta(days=10)
    altered = window.copy()
    mask = altered["date"] == day - pd.Timedelta(days=days_before)
    for column in ("demand", "wind", "solar"):
        altered.loc[mask, column] = altered.loc[mask, column] * 1.5
    columns = sum(window_feature_groups(feature_params).values(), [])
    before = build_window_features(window, feature_params, holidays)
    after = build_window_features(altered, feature_params, holidays)
    same = before.loc[before["date"] == day, columns].reset_index(drop=True)
    other = after.loc[after["date"] == day, columns].reset_index(drop=True)
    assert (not same.equals(other)) == changes
