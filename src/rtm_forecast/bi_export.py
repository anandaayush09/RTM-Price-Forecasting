"""Tables for the Power BI report: forecasts against prices as a star schema, and the cost of a
flexible load scheduled with a forecast.

Everything here reads forecasts that were already made; nothing fits a model. The tables hold
per-block prices, so they are written to a git-ignored folder and never published.

The flexible load: a buyer needs 1 MWh in each of ``k`` blocks of a day and may choose which.
Once the DAM results of the day are known (when the day-ahead forecast is made), the buyer picks
the ``k`` blocks with the lowest forecast and buys there at the real-time price. The cost of
that choice is compared with a flat profile (the mean price of the day) and with perfect
foresight (the ``k`` cheapest blocks in hindsight). The buyer is assumed to take the price, so
the purchase does not move it.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from rtm_forecast.calendar import calendar_features
from rtm_forecast.dashboard import BLOCK_MINUTES
from rtm_forecast.intervals import cap_state, conformal_adjust

INTERVAL_COLUMNS = ["lo50", "hi50", "lo90", "hi90"]
FINAL_MODEL = "cap_mixture"
# days before a day that teach the margin of its intervals (as in production.py)
MARGIN_DAYS = 60

# model key: display name, family, order on the charts
MODELS = {
    "cap_mixture": ("Final model (two-stage)", "final", 1),
    "cap_hard": ("Two-stage, hard switch", "variant", 2),
    "catboost": ("CatBoost (tuned)", "tuned", 3),
    "lightgbm": ("LightGBM (tuned)", "tuned", 4),
    "phase1_xgboost": ("XGBoost (Phase 1)", "Phase 1", 5),
    "phase1_random_forest": ("Random forest (Phase 1)", "Phase 1", 6),
    "lear": ("LEAR", "statistical", 7),
    "mstl_ets": ("MSTL-ETS", "statistical", 8),
    "chronos_bolt": ("Chronos-Bolt", "pretrained", 9),
    "timesfm": ("TimesFM", "pretrained", 10),
    "nhits": ("N-HiTS", "neural", 11),
    "tft": ("TFT", "neural", 12),
    "dam_price": ("DAM price", "reference", 13),
    "naive_yesterday": ("Same block yesterday", "reference", 14),
    "naive_lastweek": ("Same block last week", "reference", 15),
}
# columns of the holdout forecast table that are reference forecasts
HOLDOUT_REFERENCES = {
    "rtm_price_lag1d": "naive_yesterday",
    "rtm_price_lag7d": "naive_lastweek",
    "dam_price": "dam_price",
}
# hours (start of block) of each part of the day
DAY_BANDS = [(0, "night"), (6, "morning"), (10, "solar hours"), (17, "evening")]
STATE_NAMES = {0: "cap unlikely", 1: "cap possible", 2: "cap likely", 3: "cap called"}


def corrected_intervals(raw: pd.DataFrame, point: pd.Series, cap: float) -> pd.DataFrame:
    """The intervals of the final model as it publishes them: each day's raw ends moved by the
    margin learned on the last ``MARGIN_DAYS`` days before it, separately for each cap state.

    ``raw`` has ``date``, ``block``, ``actual`` and the raw ends; ``point`` is the point forecast
    in the same order. Returns the frame with the corrected ends in place of the raw ones (missing
    on the first days, which have too few earlier days) and ``state``, the cap state from the raw
    ends, which is what the model knows when it forecasts."""
    table = raw[["date", "block", "actual"]].assign(
        state=cap_state(point.to_numpy(), raw["hi50"].to_numpy(), raw["hi90"].to_numpy(), cap)
    )
    out = table[["date", "block", "state"]].copy()
    for tag in (50, 90):
        ends = table.assign(lo=raw[f"lo{tag}"].to_numpy(), hi=raw[f"hi{tag}"].to_numpy())
        done = conformal_adjust(ends, tag / 100, MARGIN_DAYS, cap=cap, group="state")
        out = out.merge(
            done[["date", "block", "lo_adj", "hi_adj"]].rename(
                columns={"lo_adj": f"lo{tag}", "hi_adj": f"hi{tag}"}
            ),
            on=["date", "block"],
            how="left",
        )
    return out


def load_window_predictions(folder: Path, cap: float) -> pd.DataFrame:
    """Forecasts of the 2025-26 folds: one ``predictions_<model>.parquet`` per model, plus the
    intervals of the final model from ``intervals_cap_mixture.parquet``. Those files hold the
    raw ends of the mixture; the table gets the corrected ones, as ``scripts/intervals_window.py``
    scores them and as the daily commands publish them."""
    parts = [
        pd.read_parquet(path)[["date", "block", "actual", "prediction", "model", "period"]]
        for path in sorted(folder.glob("predictions_*.parquet"))
    ]
    if not parts:
        raise FileNotFoundError(f"no predictions_*.parquet in {folder}")
    frame = pd.concat(parts, ignore_index=True)
    raw = pd.read_parquet(folder / "intervals_cap_mixture.parquet").sort_values(["date", "block"])
    point = frame[frame["model"] == FINAL_MODEL].set_index(["date", "block"])["prediction"]
    keys = pd.MultiIndex.from_frame(raw[["date", "block"]])
    if point.reindex(keys).isna().any():
        raise ValueError("intervals do not cover every forecast of the final model")
    intervals = corrected_intervals(raw, pd.Series(point.reindex(keys).to_numpy()), cap)
    frame = frame.merge(
        intervals.assign(model=FINAL_MODEL), on=["date", "block", "model"], how="left"
    )
    final = (frame["model"] == FINAL_MODEL).to_numpy()
    if frame.loc[final, "state"].isna().any():
        raise ValueError("intervals do not cover every forecast of the final model")
    return frame.assign(evaluation="2025-26")


def load_holdout_predictions(folder: Path) -> pd.DataFrame:
    """Forecasts of the holdout days: the daily loop of the final model (with its intervals and
    the reference forecasts) and the other models of the comparison."""
    loop = pd.read_parquet(folder / "holdout_forecasts.parquet")
    keys = loop[["date", "block"]]
    parts = [
        keys.assign(
            actual=loop["rtm_price"],
            prediction=loop["point"],
            model=FINAL_MODEL,
            state=loop["state"],
            **{name: loop[name] for name in INTERVAL_COLUMNS},
        )
    ]
    parts += [
        keys.assign(actual=loop["rtm_price"], prediction=loop[column], model=model)
        for column, model in HOLDOUT_REFERENCES.items()
    ]
    parts += [
        pd.read_parquet(path)[["date", "block", "actual", "prediction", "model"]]
        for path in sorted(folder.glob("predictions_*.parquet"))
    ]
    frame = pd.concat(parts, ignore_index=True)
    return frame.assign(period="holdout", evaluation="holdout")


def _rank_in_day(
    frame: pd.DataFrame, column: str, descending: bool = False, ties: tuple[str, ...] = ()
) -> pd.Series:
    """Rank of ``column`` within each day and model (1 is the lowest, or the highest if
    ``descending``). Ties go to the larger value of each column in ``ties`` in turn (missing
    counts as the smallest), then to the earlier block."""
    keys = [column, *ties]
    work = frame[["evaluation", "model", "date", "block", *keys]].copy()
    sign = -1.0 if descending else 1.0
    for key in keys:
        work[key] = sign * work[key].astype(float) if key == column else -work[key].astype(float)
        work[key] = work[key].fillna(np.inf)
    ordered = work.sort_values(["evaluation", "model", "date", *keys, "block"])
    ranks = ordered.groupby(["evaluation", "model", "date"]).cumcount() + 1
    return ranks.reindex(frame.index)


def fact_table(predictions: pd.DataFrame, cap: float) -> pd.DataFrame:
    """One row per day, block and model with the error, the cap flags and the ranks in the day.

    ``cap_state`` is the final model's view of the block (see ``intervals.cap_state``) and is
    shared by every model on that block, so errors of all models can be split by it. It is
    taken from the ``state`` column of the final model's rows when there is one (the state from
    its raw interval ends) and is missing where the final model had no corrected interval (the
    first 14 days of each series)."""
    frame = predictions.reset_index(drop=True).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    duplicated = frame.duplicated(["evaluation", "model", "date", "block"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} repeated forecasts of a block")
    frame["abs_error"] = (frame["actual"] - frame["prediction"]).abs()
    frame["actual_at_cap"] = frame["actual"].ge(cap).where(frame["actual"].notna())
    frame["predicted_at_cap"] = frame["prediction"].ge(cap)
    frame["rank_in_day"] = _rank_in_day(frame, "prediction")
    frame["actual_rank_in_day"] = _rank_in_day(frame, "actual")
    # for selling: the highest forecast first; among forecasts at the same price (many sit at
    # the cap) the block whose lower interval ends are higher comes first, as the model is
    # surer that the price will be high there. Only quantities known when the day is forecast.
    frame["rank_high_in_day"] = _rank_in_day(frame, "prediction", True, ("lo90", "lo50"))
    frame["actual_rank_high_in_day"] = _rank_in_day(frame, "actual", True)
    final = frame[frame["model"] == FINAL_MODEL]
    has_band = final["hi90"].notna()
    if "state" in frame.columns:
        # the state the model had when it forecast the block (from its raw interval ends)
        states = final["state"].where(has_band)
    else:
        states = pd.Series(np.nan, index=final.index)
        states[has_band] = cap_state(
            final.loc[has_band, "prediction"].to_numpy(),
            final.loc[has_band, "hi50"].to_numpy(),
            final.loc[has_band, "hi90"].to_numpy(),
            cap,
        )
    state_of_block = final[["evaluation", "date", "block"]].assign(cap_state=states)
    frame = frame.merge(state_of_block, on=["evaluation", "date", "block"], how="left")
    frame["cap_state"] = frame["cap_state"].astype("Int64")
    columns = [
        "date",
        "block",
        "model",
        "evaluation",
        "period",
        "actual",
        "prediction",
        "abs_error",
        *INTERVAL_COLUMNS,
        "actual_at_cap",
        "predicted_at_cap",
        "cap_state",
        "rank_in_day",
        "actual_rank_in_day",
        "rank_high_in_day",
        "actual_rank_high_in_day",
    ]
    return frame[columns].sort_values(["evaluation", "model", "date", "block"], ignore_index=True)


def date_table(fact: pd.DataFrame, holidays: frozenset[date]) -> pd.DataFrame:
    """One row per day: calendar fields, the evaluation and period, and whether every block of
    the day has a published price (the flexible-load comparison uses complete days only)."""
    days = (
        fact.groupby("date")
        .agg(evaluation=("evaluation", "first"), period=("period", "first"))
        .reset_index()
    )
    blocks = fact[fact["model"] == FINAL_MODEL].groupby("date")["actual"].count()
    days["priced_blocks"] = days["date"].map(blocks).fillna(0).astype(int)
    days["complete_day"] = days["priced_blocks"] == 24 * 60 // BLOCK_MINUTES
    calendar = calendar_features(days["date"], holidays)
    days["weekday"] = calendar["weekday"]
    days["weekday_name"] = days["date"].dt.day_name()
    days["is_holiday"] = calendar["is_holiday"].astype(bool)
    days["month"] = days["date"].dt.to_period("M").dt.start_time
    days["month_label"] = days["date"].dt.strftime("%b %Y")
    return days


def block_table() -> pd.DataFrame:
    """The 96 blocks of a day: start time, hour and part of the day."""
    blocks = np.arange(1, 24 * 60 // BLOCK_MINUTES + 1)
    minutes = (blocks - 1) * BLOCK_MINUTES
    hours = minutes // 60
    starts = [hour for hour, _ in DAY_BANDS]
    names = [name for _, name in DAY_BANDS]
    order = [int(np.searchsorted(starts, hour, side="right")) - 1 for hour in hours]
    return pd.DataFrame(
        {
            "block": blocks,
            "start_time": [f"{m // 60:02d}:{m % 60:02d}" for m in minutes],
            "hour": hours,
            "day_band": [names[i] for i in order],
            "band_order": order,
        }
    )


def model_table(models: list[str]) -> pd.DataFrame:
    rows = [
        {
            "model": model,
            "display_name": MODELS.get(model, (model, "other", 99))[0],
            "family": MODELS.get(model, (model, "other", 99))[1],
            "sort_order": MODELS.get(model, (model, "other", 99))[2],
            "is_final": model == FINAL_MODEL,
        }
        for model in models
    ]
    return pd.DataFrame(rows).sort_values("sort_order", ignore_index=True)


def cap_state_table() -> pd.DataFrame:
    return pd.DataFrame(
        {"cap_state": list(STATE_NAMES), "cap_state_name": list(STATE_NAMES.values())}
    ).astype({"cap_state": "Int64"})


def flexible_load_cost(fact: pd.DataFrame, k: int, side: str = "buy") -> pd.DataFrame:
    """Per day and model: mean price of the ``k`` blocks picked with the forecast, the flat
    price (mean of the day) and the perfect-foresight price (mean of the ``k`` best blocks).

    ``side`` "buy" picks the ``k`` blocks with the lowest forecast; "sell" the ``k`` with the
    highest (a seller of flexible output, a battery discharging, a load that can be curtailed).
    Only days with a price in every block are used."""
    if not 1 <= k <= 96:
        raise ValueError("k must be between 1 and 96")
    if side not in ("buy", "sell"):
        raise ValueError("side must be buy or sell")
    rank, actual_rank = (
        ("rank_in_day", "actual_rank_in_day")
        if side == "buy"
        else ("rank_high_in_day", "actual_rank_high_in_day")
    )
    priced = fact.groupby(["evaluation", "model", "date"])["actual"].transform("count")
    days = fact[priced == 24 * 60 // BLOCK_MINUTES]
    days = days.assign(
        chosen=days["actual"].where(days[rank] <= k),
        oracle=days["actual"].where(days[actual_rank] <= k),
    )
    table = (
        days.groupby(["evaluation", "period", "model", "date"])
        .agg(chosen=("chosen", "mean"), flat=("actual", "mean"), oracle=("oracle", "mean"))
        .reset_index()
    )
    return table.assign(k=k, side=side)


def value_summary(costs: pd.DataFrame) -> pd.DataFrame:
    """Per side, evaluation, period and model: mean prices and the share of the possible gain
    that the forecast captures, summed over days (1 is perfect foresight, 0 is no better than a
    flat profile). Buying: ``(flat - chosen) / (flat - oracle)``; selling: ``(chosen - flat) /
    (oracle - flat)``."""
    keys = ["side", "evaluation", "period", "model", "k"]
    summary = costs.groupby(keys).agg(
        days=("date", "nunique"),
        chosen=("chosen", "mean"),
        flat=("flat", "mean"),
        oracle=("oracle", "mean"),
    )
    sign = np.where(costs["side"] == "buy", 1.0, -1.0)
    sums = (
        costs.assign(
            gap=sign * (costs["flat"] - costs["oracle"]),
            saved=sign * (costs["flat"] - costs["chosen"]),
        )
        .groupby(keys)[["gap", "saved"]]
        .sum()
    )
    summary["value_captured"] = sums["saved"] / sums["gap"]
    return summary.reset_index()


def write_tables(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet", index=False)
