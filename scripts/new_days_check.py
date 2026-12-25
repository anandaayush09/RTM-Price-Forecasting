r"""Run the daily loop over days that came after the comparison and score it.

    python scripts/new_days_check.py --first-day 2026-11-01 --last-day 2026-12-24 \
        --split-day 2026-11-23

For each day D in turn: fit the final model on the days before D, forecast D with the margins
from the calibration table, and then add D to the table once its prices are known, as the
commands ``fit``, ``forecast`` and ``settle`` do. The window table must hold the DAM results,
the demand and the published RTM prices of every day from ``--first-day`` to ``--last-day``
(set ``window.end`` in params.yaml and run ``rtm-forecast clean-window``). The calibration table
of the production folder is read and not changed.

The scores are the ones of the comparison: mean absolute error against the same block yesterday,
last week and the DAM price on the same blocks, the Diebold-Mariano p-values, the share of
published prices inside the 50 and 90 percent intervals, and the F1 of calling the cap. With
``--split-day`` the days before that day and the days from it on are scored apart; the days from it
on are the ones of docs/forward_protocol.md and get its outcome word. Results go to
.project-local/results_window/checks and are not committed.
"""

import argparse
from pathlib import Path

import pandas as pd

from rtm_forecast.cli import _spec, _window_features
from rtm_forecast.production import fit_production, forecast_day, update_calibration
from rtm_forecast.significance import diebold_mariano

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".project-local" / "results_window" / "checks"


def outcome(model: float, yesterday: float, p: float) -> str:
    """The word docs/forward_protocol.md fixes for the main question."""
    if model >= yesterday:
        return "failed"
    return "passed" if p < 0.05 else "inconclusive"


def score(result: pd.DataFrame, cap: float) -> dict[str, float]:
    """Scores on the blocks where the price and all three simple forecasts exist."""
    others = {"yesterday": "rtm_price_lag1d", "last_week": "rtm_price_lag7d", "dam": "dam_price"}
    common = result.dropna(subset=["rtm_price", "point", *others.values()])
    actual = common["rtm_price"]
    columns = {"model": "point", **others}
    errors = pd.DataFrame({name: (actual - common[col]).abs() for name, col in columns.items()})
    daily = errors.groupby(common["date"]).mean()
    at_cap, called = (actual >= cap).to_numpy(), (common["point"] >= cap).to_numpy()
    tp = float((at_cap & called).sum())
    scores = {
        "days": float(len(daily)),
        "blocks": float(len(common)),
        **{f"mae_{name}": float(errors[name].mean()) for name in columns},
        "cap_share": float(at_cap.mean()),
        "cap_f1": 2 * tp / max(1.0, float(at_cap.sum() + called.sum())),
    }
    for name in others:
        _, p = diebold_mariano(daily["model"].to_numpy(), daily[name].to_numpy())
        scores[f"p_vs_{name}"] = float(p)
    for tag in (50, 90):
        inside = (actual >= common[f"lo{tag}"]) & (actual <= common[f"hi{tag}"])
        scores[f"inside_{tag}"] = float(inside.mean())
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-day", required=True)
    parser.add_argument("--last-day", required=True)
    parser.add_argument("--params", type=Path, default=ROOT / "params.yaml")
    parser.add_argument(
        "--calibration", type=Path, help="default: the table of the production folder"
    )
    parser.add_argument("--split-day", help="score the days before and from this day apart")
    args = parser.parse_args()
    first, last = pd.Timestamp(args.first_day), pd.Timestamp(args.last_day)
    production, spec = _spec(args.params)
    features = _window_features(args.params)
    calibration = pd.read_parquet(args.calibration or production.calibration_path)
    calibration = calibration[calibration["date"] < first].reset_index(drop=True)
    days = [d for d in sorted(features["date"].unique()) if first <= d <= last]
    if not days:
        raise SystemExit("the window table has no day in that range")
    parts = []
    for day in map(pd.Timestamp, days):
        rows = features[features["date"] == day]
        model = fit_production(features, spec, before=day)
        forecast = forecast_day(model, rows, calibration)
        prices = rows[["date", "block", "rtm_price"]]
        if prices["rtm_price"].notna().any():
            calibration = update_calibration(calibration, forecast, prices)
        columns = ["date", "block", "rtm_price", "rtm_price_lag1d", "rtm_price_lag7d", "dam_price"]
        parts.append(forecast.merge(rows[columns], on=["date", "block"]))
        print(f"{day:%Y-%m-%d} done (fitted on {model.train_days} days)", flush=True)
    result = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"new_days_{first:%Y%m%d}_{last:%Y%m%d}"
    result.to_parquet(OUT / f"{name}_forecasts.parquet", index=False)
    if result["rtm_price"].isna().all():
        print("no published prices in the range: nothing to score")
        return
    periods = {"all days": result}
    if args.split_day:
        split = pd.Timestamp(args.split_day)
        periods = {
            f"before {split:%Y-%m-%d}": result[result["date"] < split],
            f"from {split:%Y-%m-%d} (forward test)": result[result["date"] >= split],
            **periods,
        }
    table = pd.DataFrame({label: score(part, spec.cap) for label, part in periods.items()})
    print(f"\n{table.round(4).to_string()}")
    table.to_csv(OUT / f"{name}_scores.csv")
    if args.split_day:
        main_part = table.iloc[:, 1]
        word = outcome(
            main_part["mae_model"], main_part["mae_yesterday"], main_part["p_vs_yesterday"]
        )
        print(f"\nforward test: {word}")


if __name__ == "__main__":
    main()
