"""The comparison with demand one day old (not available at bid time) against two days old.

    python scripts/before_after.py

Reads the forecasts of both runs (private) and prints the mean absolute error of each model before
and after, per period and, for the test days, by month, by whether the block settled at the cap and
by time of day. Results go to .project-local/results_window/checks and are not committed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rtm_forecast.config import load_window_experiment_params

ROOT = Path(__file__).resolve().parents[1]
BEFORE = ROOT / ".project-local" / "results_window_lag1"
AFTER = ROOT / ".project-local" / "results_window"
MODELS = ["lightgbm", "catboost", "cap_hard", "cap_mixture"]


def load(folder: Path) -> pd.DataFrame:
    frame = pd.concat(
        [pd.read_parquet(folder / f"predictions_{name}.parquet") for name in MODELS],
        ignore_index=True,
    )
    return frame[frame["actual"].notna()]


def slices(frame: pd.DataFrame, cap: float) -> pd.DataFrame:
    """One row per forecast and group it belongs to, with the absolute error."""
    error = (frame["actual"] - frame["prediction"]).abs()
    hours = (frame["block"] - 1) // 16 * 4
    groups = {
        "period": frame["period"],
        "month": frame["date"].dt.strftime("%Y-%m"),
        "price": pd.Series(np.where(frame["actual"] >= cap, "at cap", "below cap"), frame.index),
        "time of day": hours.map(lambda h: f"{h:02d}:00 to {h + 4:02d}:00"),
    }
    test = frame["period"] == "test"
    parts = []
    for kind, label in groups.items():
        # the periods cover all forecast days, the other groups the test days only
        keep = slice(None) if kind == "period" else test
        parts.append(
            pd.DataFrame(
                {"model": frame["model"], "kind": kind, "group": label, "error": error}
            ).loc[keep]
        )
    every = pd.DataFrame(
        {"model": frame["model"], "kind": "period", "group": "all", "error": error}
    )
    return pd.concat([*parts, every], ignore_index=True)


def main() -> None:
    cap = load_window_experiment_params(ROOT / "params.yaml").price_cap
    keys = ["kind", "group", "model"]
    table = pd.DataFrame(
        {
            "before": slices(load(BEFORE), cap).groupby(keys)["error"].mean(),
            "after": slices(load(AFTER), cap).groupby(keys)["error"].mean(),
        }
    )
    table["change"] = table["after"] - table["before"]
    with pd.option_context("display.max_rows", 200):
        print(table.round(1).to_string())
    (AFTER / "checks").mkdir(parents=True, exist_ok=True)
    table.reset_index().to_csv(AFTER / "checks" / "before_after.csv", index=False)


if __name__ == "__main__":
    main()
