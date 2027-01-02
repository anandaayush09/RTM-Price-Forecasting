import importlib.util
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from rtm_forecast.production import Spec, fit_production

PARAMS = {
    "n_estimators": 20,
    "learning_rate": 0.1,
    "num_leaves": 8,
    "min_child_samples": 5,
    "subsample": 0.5,
    "subsample_freq": 1,
}


def _script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "seed_spread.py"
    spec = importlib.util.spec_from_file_location("seed_spread", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _features(count: int) -> pd.DataFrame:
    """The price is at the cap when x is large, and about 3000 + 500 x otherwise."""
    rng = np.random.default_rng(0)
    rows = count * 96
    x = rng.normal(size=rows)
    below = 3000 + 500 * x + rng.normal(scale=150, size=rows)
    price = np.where(x > 0.3, 10000.0, below)
    return pd.DataFrame(
        {
            "date": pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(rows) // 96, unit="D"),
            "block": np.tile(np.arange(1, 97), count),
            "x": x,
            "rtm_price": price,
            "rtm_price_lag1d": price,
            "rtm_price_lag7d": price,
            "dam_price": price,
            "target_observed": True,
        }
    )


def test_forecast_is_the_final_model_fitted_each_day_with_the_given_seed() -> None:
    features = _features(12)
    spec = Spec(columns=("x",), params=PARAMS, seed=0, cap=10000.0)
    days = sorted(features["date"].unique())[-2:]
    forecast = _script().forecast
    result = forecast(features, spec, days, 3)
    expected = [
        fit_production(features, replace(spec, seed=3), before=day).raw(
            features[features["date"] == day]
        )["point"]
        for day in days
    ]
    np.testing.assert_allclose(result["prediction"], pd.concat(expected))
    assert not np.allclose(result["prediction"], forecast(features, spec, days, 4)["prediction"])


def test_a_stopped_run_reuses_the_saved_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    features = _features(6)
    days = sorted(features["date"].unique())[-3:]
    asked: list[int] = []

    def fake(table: pd.DataFrame, spec: Spec, chunk: list[pd.Timestamp], seed: int) -> pd.DataFrame:
        if len(asked) == 1:
            asked.append(0)
            raise MemoryError
        asked.append(len(chunk))
        return table[table["date"].isin(chunk)][["date", "block"]]

    monkeypatch.setattr(script, "forecast", fake)
    monkeypatch.setattr(script, "SAVE_EVERY_DAYS", 2)
    spec = Spec(columns=("x",), params=PARAMS, seed=0, cap=10000.0)
    target = tmp_path / "predictions.parquet"
    with pytest.raises(MemoryError):
        script.saved_forecast(features, spec, days, 0, target)
    assert not target.exists()
    assert len(script.saved_forecast(features, spec, days, 0, target)) == 3 * 96
    assert asked == [2, 0, 1]  # the first part was not forecast again
    assert len(script.saved_forecast(features, spec, days, 0, target)) == 3 * 96
    assert asked == [2, 0, 1]


def test_scores_and_spread_over_seeds() -> None:
    script = _script()
    frame = _features(2).rename(columns={"rtm_price": "actual"})
    frame["actual"] = 5000.0
    frame["prediction"] = 5100.0
    frame["rtm_price_lag1d"] = 5300.0
    frame.loc[0, "dam_price"] = np.nan  # the block drops out for every forecast
    frame.loc[0, "prediction"] = 90000.0
    scores = script.score(frame)
    assert scores["blocks"] == 191 and scores["days"] == 2
    assert scores["mae_model"] == pytest.approx(100.0)
    assert scores["mae_yesterday"] == pytest.approx(300.0)
    assert scores["difference"] == pytest.approx(-200.0)

    rows = [
        {"period": "test", "seed": seed, "mae_model": mae, "difference": mae - 300.0}
        for seed, mae in enumerate((100.0, 110.0, 150.0))
    ]
    table = script.spread(pd.DataFrame(rows)).set_index("measure")
    assert table.loc["mae_model", ["seeds", "mean", "min", "max"]].tolist() == [3, 120, 100, 150]
    assert table.loc["difference", ["mean", "min", "max"]].tolist() == [-180, -200, -150]


def test_seed_zero_has_to_give_the_published_error() -> None:
    check = _script().check_seed_zero
    check("test", 737.04)
    check("holdout", 813.58)
    with pytest.raises(SystemExit, match="published 813.6"):
        check("holdout", 817.5)
