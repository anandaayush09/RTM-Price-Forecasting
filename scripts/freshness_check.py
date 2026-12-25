"""How much the final model loses when it is older, or when the latest daily report is missing.

    python scripts/freshness_check.py

On the 60 test days of the 2025-26 window the final forecast (cap-aware mixture) is made by a model
fitted 1, 7 and 30 days before the forecast day, and once more by the 1-day-old model with the
inputs from the latest daily report (demand, wind, solar, net demand of D - 2) left empty. The
1-day-old forecast is the one of the comparison. This only describes the model; daily refitting
stays. Results go to .project-local/results_window/checks and are not committed.
"""

import json
import time

import numpy as np
import pandas as pd
from benchmark_window import Inputs, read_setup

from rtm_forecast import models

AGES = (1, 7, 30)
LABELS = {1: "1 day old", 7: "7 days old", 30: "30 days old"}


def latest_report_columns(columns: list[str], lag: int) -> list[str]:
    names = ("demand", "wind", "solar", "net_demand")
    return [c for c in columns if c in {f"{name}_lag{lag}d" for name in names}]


def main() -> None:
    inputs = Inputs(False)
    setup = read_setup(inputs)
    best = json.loads((inputs.out / "best_params.json").read_text(encoding="utf-8"))
    frame, columns = setup["frame"], setup["columns"]
    exp = inputs.experiment
    predictor = models.cap_aware_predictors(
        columns, setup["transform"], best["lightgbm"]["params"], exp.seed, exp.price_cap
    )["cap_mixture"]
    missing = latest_report_columns(columns, min(inputs.feature_params.window_demand_lags_days))
    days = [pd.Timestamp(d) for d in frame["date"].drop_duplicates().sort_values()]
    test = list(inputs.periods.test)
    position = {day: i for i, day in enumerate(days)}
    # a model fitted on the days before day t forecasts day t + age - 1 when it is "age" days old
    fits: dict[int, list[tuple[int, pd.Timestamp]]] = {}
    for day in test:
        for age in AGES:
            fits.setdefault(position[day] - (age - 1), []).append((age, day))
    parts = []
    started = time.time()
    for done, (cut, wanted) in enumerate(sorted(fits.items()), start=1):
        train = frame[(frame["date"] < days[cut]) & frame["target_observed"]]
        rows = frame[frame["date"].isin([day for _, day in wanted])]
        blank = rows[rows["date"].isin([day for age, day in wanted if age == 1])].copy()
        blank[missing] = np.nan
        # one fit serves all the rows: the predictor is given them together
        both = pd.concat([rows, blank], ignore_index=True)
        values = predictor(train, both)
        table = both[["date", "block", "rtm_price"]].assign(prediction=values)
        normal, empty = table.iloc[: len(rows)], table.iloc[len(rows) :]
        for age, day in wanted:
            parts.append(normal[normal["date"] == day].assign(variant=LABELS[age]))
            if age == 1:
                parts.append(empty[empty["date"] == day].assign(variant="1 day old, no report"))
        print(f"fit {done}/{len(fits)} ({time.time() - started:.0f}s)", flush=True)
    result = pd.concat(parts, ignore_index=True).rename(columns={"rtm_price": "actual"})
    out = inputs.out / "checks"
    out.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out / "freshness_forecasts.parquet", index=False)

    keys = ["date", "block"]
    stored = pd.read_parquet(inputs.out / "predictions_cap_mixture.parquet")
    stored = stored[stored["date"].isin(test)].set_index(keys)["prediction"]
    one = result[result["variant"] == LABELS[1]].set_index(keys)["prediction"]
    gap = (one - stored.loc[one.index]).abs().max()
    print(f"\n1 day old against the stored comparison, largest difference: {gap:.6f}")
    scored = result[result["actual"].notna()].assign(
        error=lambda t: (t["actual"] - t["prediction"]).abs()
    )
    daily = scored.pivot_table(index="date", columns="variant", values="error", aggfunc="mean")
    print(f"\nmean daily MAE on {len(daily)} test days")
    print(daily.mean().round(1).to_string())
    daily.to_csv(out / "freshness_daily_mae.csv")


if __name__ == "__main__":
    main()
