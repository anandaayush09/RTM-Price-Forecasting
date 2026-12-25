"""Forecast-time inputs for the 2025-26 window.

Day D is forecast before bidding for its first block opens, at 22:45 on day D - 1. By then the RTM
prices and bids of D - 1 and the day-ahead market (DAM) results of D are out, but the Grid-India
report on D - 1 is not: it is posted the next morning. So demand, wind and solar are taken two days
back. ``SOURCES`` and ``input_availability`` record this, and a test holds every input group to it.
The joined window table has the column names of the old clean table, so the old builder is reused. A
few inputs that the audit pointed to are added: the DAM bid ratio of day D, and wind, solar and net
demand of earlier days.
"""

import dataclasses
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from rtm_forecast.config import FeatureParams
from rtm_forecast.features import (
    _day_matrix,
    _lagged,
    _long,
    build_features,
    feature_groups,
    fill_rtm,
)


@dataclass(frozen=True)
class Source:
    """When a source publishes the values of a day, in hours after that day begins (India time)."""

    hour: float
    note: str


SOURCES = {
    "calendar": Source(float("-inf"), "known in advance"),
    # 15:00 the day before, a late reading of secondary sources (no official timetable read).
    "dam": Source(-9.0, "results for a day are out by the afternoon of the day before"),
    "rtm": Source(22.75, "the last session of a day clears by 22:45 on that day"),
    # The reports of the 2025-26 window were posted 9.0 to 19.2 hours after their day ended.
    "grid_report": Source(43.2, "Grid-India daily report, posted the day after"),
}
# Bidding for the first block of day D opens at 22:45 on D - 1.
DEADLINE_HOUR = 22.75


def published_hour(source: str, lag_days: int) -> float:
    """Hours after day D - 1 begins at which the value ``lag_days`` days before day D is out."""
    return (1 - lag_days) * 24 + SOURCES[source].hour


def input_availability(params: FeatureParams) -> dict[str, tuple[str, int]]:
    """For each input group its source and the age in days of its newest value (0 is day D)."""
    report = min(params.window_demand_lags_days)
    return {
        "calendar": ("calendar", 0),
        "dam_today": ("dam", 0),
        "dam_change": ("dam", 0),
        "rtm_lags": ("rtm", 1),
        "spread_lag": ("rtm", 1),
        "demand_lags": ("grid_report", report),
        "dam_bids": ("dam", 0),
        "rtm_bids": ("rtm", 1),
        "weather_lags": ("grid_report", report),
        "net_demand": ("grid_report", report),
    }


def one_demand_definition(window: pd.DataFrame) -> pd.Series:
    """Demand without storage load. From June 2026 the sheet counts it; before that it did not."""
    return window["demand"] - window["storage_demand"].fillna(0.0)


def extra_groups(params: FeatureParams) -> dict[str, list[str]]:
    lags = params.window_demand_lags_days
    return {
        "dam_bids": ["dam_bid_ratio"],
        "rtm_bids": ["rtm_bid_ratio_lag1d"],
        "weather_lags": [f"{name}_lag{d}d" for name in ("wind", "solar") for d in lags],
        "net_demand": [f"net_demand_lag{d}d" for d in lags],
    }


def window_feature_groups(params: FeatureParams) -> dict[str, list[str]]:
    report = params.window_demand_lags_days
    return {**feature_groups(params, report), **extra_groups(params)}


def build_window_features(
    window: pd.DataFrame,
    params: FeatureParams,
    holidays: frozenset[date],
    one_definition: bool = True,
) -> pd.DataFrame:
    """One row per (day, block) with the target ``rtm_price`` and the inputs known beforehand.

    With ``one_definition`` the storage load is taken out of demand; otherwise demand is as
    published. Missing demand, wind and solar are not filled: the lagged inputs stay missing
    where the sheet had no usable reading, and a model that cannot take missing values leaves
    them out.
    """
    table = window.copy()
    if one_definition:
        table["demand"] = one_demand_definition(window)
    # Missing demand was masked when the window was built, so the old test for stale or copied
    # demand and for early days is switched off.
    lags = params.window_demand_lags_days
    base = build_features(table, dataclasses.replace(params, demand_policy="keep"), holidays, lags)

    demand = _day_matrix(table, "demand")
    wind = _day_matrix(table, "wind")
    solar = _day_matrix(table, "solar")
    net = demand - wind - solar
    filled = fill_rtm(table, params.imputation)
    rtm_ratio = (
        _day_matrix(filled, "rtm_purchase_bid") / _day_matrix(filled, "rtm_selling_bid")
    ).transform(np.log)
    dam_ratio = (
        _day_matrix(table, "dam_purchase_bid") / _day_matrix(table, "dam_selling_bid")
    ).transform(np.log)
    extra: dict[str, pd.DataFrame] = {
        "dam_bid_ratio": dam_ratio,
        "rtm_bid_ratio_lag1d": _lagged(rtm_ratio, 1),
    }
    for name, matrix in (("wind", wind), ("solar", solar), ("net_demand", net)):
        extra.update({f"{name}_lag{d}d": _lagged(matrix, d) for d in lags})
    added = pd.concat([_long(matrix, name) for name, matrix in extra.items()], axis=1)
    return base.merge(added.reset_index(), on=["date", "block"], how="left", validate="one_to_one")
