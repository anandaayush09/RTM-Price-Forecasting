"""How much the error of the final model depends on the random seed.

    python scripts/seed_spread.py --holdout-params <params file>

The model draws random rows and columns while it fits (``subsample`` and ``colsample_bytree``
below 1), and every published score uses seed 0. Here the same model, with the same inputs and
settings, is run with seeds 0 to 4 on the 60 test days of the 2025-26 window (``params.yaml``) and
on the 245 holdout days (the holdout params file), refitted every day. The seeds were fixed before
the run. Nothing is tuned, no seed is chosen and no published number changes. Seed 0 has to give
the published error, otherwise the run stops.

Forecasts are saved every 30 days of each seed and period, so a stopped run continues where it
was. Results go to .project-local/results_window/seed_spread and are not
committed.
"""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from rtm_forecast.backtest import rolling_origin
from rtm_forecast.cli import _spec, _window_features
from rtm_forecast.config import load_window_experiment_params
from rtm_forecast.models import cap_aware_predictors
from rtm_forecast.production import POINT_LEVELS, Spec
from rtm_forecast.splits import make_periods

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".project-local" / "results_window" / "seed_spread"
SEEDS = (0, 1, 2, 3, 4)
# the period fixed in docs/holdout_protocol.md
HOLDOUT_DAYS = (pd.Timestamp("2025-03-01"), pd.Timestamp("2025-10-31"))
# mean absolute error with seed 0, as in docs/report.md
PUBLISHED = {"test": 737.0, "holdout": 813.6}
SAVE_EVERY_DAYS = 30
INPUTS = ["rtm_price_lag1d", "rtm_price_lag7d", "dam_price"]


def forecast(
    features: pd.DataFrame, spec: Spec, days: Sequence[pd.Timestamp], seed: int
) -> pd.DataFrame:
    """The point forecast of the final model with ``seed`` for every block of ``days``."""
    predictor = cap_aware_predictors(
        spec.columns, spec.transform, spec.params, seed, spec.cap, POINT_LEVELS
    )["cap_mixture"]
    result = rolling_origin(features, days, predictor, "final")
    return result.merge(features[["date", "block", *INPUTS]], on=["date", "block"])


def _save(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    table.to_parquet(temporary, index=False)
    temporary.replace(path)


def saved_forecast(
    features: pd.DataFrame,
    spec: Spec,
    days: Sequence[pd.Timestamp],
    seed: int,
    target: Path,
) -> pd.DataFrame:
    """``forecast``, kept in ``target``; parts saved on the way are reused after a stop."""
    if target.exists():
        return pd.read_parquet(target)
    parts = []
    for first in range(0, len(days), SAVE_EVERY_DAYS):
        chunk = days[first : first + SAVE_EVERY_DAYS]
        part = target.parent / "parts" / f"{target.stem}_{chunk[0]:%Y-%m-%d}.parquet"
        if not part.exists():
            started = time.time()
            _save(forecast(features, spec, chunk, seed), part)
            print(f"{part.stem}: {len(chunk)} days, {time.time() - started:.0f}s", flush=True)
        parts.append(pd.read_parquet(part))
    result = pd.concat(parts, ignore_index=True)
    _save(result, target)
    return result


def score(result: pd.DataFrame) -> dict[str, float]:
    """Error of the model and of the same block yesterday, on the blocks that have a price and
    every simple forecast (the blocks the published scores use)."""
    common = result.dropna(subset=["actual", *INPUTS])
    model = float((common["actual"] - common["prediction"]).abs().mean())
    yesterday = float((common["actual"] - common["rtm_price_lag1d"]).abs().mean())
    return {
        "days": int(common["date"].nunique()),
        "blocks": len(common),
        "mae_model": model,
        "mae_yesterday": yesterday,
        "difference": model - yesterday,
    }


def spread(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean, minimum and maximum over the seeds, one row per period and measure."""
    long = scores.melt(
        id_vars=["period", "seed"], value_vars=["mae_model", "difference"], var_name="measure"
    )
    table = long.groupby(["period", "measure"])["value"].agg(["count", "mean", "min", "max"])
    return table.rename(columns={"count": "seeds"}).reset_index()


def check_seed_zero(period: str, mae: float) -> None:
    if round(mae, 1) != PUBLISHED[period]:
        raise SystemExit(
            f"seed 0 gives {mae:.1f} on the {period} days, published {PUBLISHED[period]}"
        )


def periods(holdout_params: Path) -> dict[str, tuple[pd.DataFrame, Spec, list[pd.Timestamp]]]:
    """Inputs, model settings and scored days of both periods."""
    experiment = load_window_experiment_params(ROOT / "params.yaml")
    found = {}
    for name, params in (("test", ROOT / "params.yaml"), ("holdout", holdout_params)):
        _, spec = _spec(params)
        features = _window_features(params)
        days = [pd.Timestamp(d) for d in sorted(features["date"].unique())]
        if name == "test":
            days = make_periods(days, experiment.validation_days, experiment.test_days).test
        else:
            days = [d for d in days if HOLDOUT_DAYS[0] <= d <= HOLDOUT_DAYS[1]]
        found[name] = (features, spec, days)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-params", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    data = periods(args.holdout_params)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in sorted(args.seeds):
        for period, (features, spec, days) in data.items():
            target = OUT / f"predictions_{period}_seed{seed}.parquet"
            result = saved_forecast(features, spec, days, seed, target)
            row = {"period": period, "seed": seed, **score(result)}
            print(
                f"seed {seed}, {period}: MAE {row['mae_model']:.1f}, yesterday "
                f"{row['mae_yesterday']:.1f}, difference {row['difference']:.1f} "
                f"({row['days']} days, {row['blocks']} blocks)",
                flush=True,
            )
            if seed == 0:
                check_seed_zero(period, row["mae_model"])
            rows.append(row)
    # a run of one seed (to time it) does not replace the summary
    if len(args.seeds) > 1:
        scores = pd.DataFrame(rows)
        table = spread(scores)
        scores.to_csv(OUT / "seed_scores.csv", index=False)
        table.to_csv(OUT / "seed_spread.csv", index=False)
        print("\n" + table.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
