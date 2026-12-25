"""How often a test on a short new period would find the gain over yesterday's price.

    python scripts/forward_power.py --days 32

The daily differences in mean absolute error (final model minus the same block yesterday) of the
60 test days of the comparison, and of the earlier holdout run, are resampled in blocks of five days
to make many periods of ``--days`` days. The share of them where the one-sided Diebold-Mariano
p-value is below 0.05 is the power, for the gain as it was and for half of it. Reads private
result files.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rtm_forecast.metrics import daily_mae
from rtm_forecast.significance import diebold_mariano

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / ".project-local" / "results_window"
BLOCK = 5
DRAWS = 10000


def window_test_differences() -> np.ndarray:
    final = pd.read_parquet(RESULTS / "predictions_cap_mixture.parquet")
    naive = pd.read_parquet(RESULTS / "predictions_naive_yesterday.parquet")
    frame = pd.concat([final, naive], ignore_index=True)
    daily = daily_mae(frame[frame["period"] == "test"])
    return (daily["cap_mixture"] - daily["naive_yesterday"]).to_numpy()


def holdout_differences(path: Path) -> np.ndarray:
    frame = pd.read_parquet(path)
    scored = frame[frame["rtm_price"].notna() & frame["rtm_price_lag1d"].notna()]
    errors = pd.DataFrame(
        {
            "date": scored["date"],
            "model": (scored["rtm_price"] - scored["point"]).abs(),
            "naive": (scored["rtm_price"] - scored["rtm_price_lag1d"]).abs(),
        }
    )
    daily = errors.groupby("date")[["model", "naive"]].mean()
    return (daily["model"] - daily["naive"]).to_numpy()


def power(differences: np.ndarray, days: int, share_of_gain: float, seed: int = 0) -> float:
    """Share of resampled periods of ``days`` days with p below 0.05, with the mean difference
    scaled to ``share_of_gain`` of what it was."""
    shifted = differences - (1.0 - share_of_gain) * differences.mean()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(shifted) - BLOCK + 1, size=(DRAWS, -(-days // BLOCK)))
    positions = (starts[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :days]
    zero = np.zeros(days)
    return float(np.mean([diebold_mariano(shifted[row], zero)[1] < 0.05 for row in positions]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=32)
    parser.add_argument(
        "--holdout",
        type=Path,
        default=RESULTS / "holdout" / "holdout_forecasts.parquet",
        help="forecasts of a holdout run",
    )
    args = parser.parse_args()
    sources = {
        "60 test days": window_test_differences(),
        "holdout days": holdout_differences(args.holdout),
    }
    for name, differences in sources.items():
        print(
            f"{name} ({len(differences)}): mean difference {differences.mean():.1f}; "
            f"power on {args.days} days {power(differences, args.days, 1.0):.2f} "
            f"with that gain, {power(differences, args.days, 0.5):.2f} with half of it"
        )


if __name__ == "__main__":
    main()
