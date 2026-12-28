import numpy as np
import pandas as pd
import pytest

from rtm_forecast.backtest import rolling_origin
from rtm_forecast.metrics import (
    daily_mae,
    expected_calibration_error,
    mae,
    mape,
    rmse,
    smape,
    summarise,
)
from rtm_forecast.significance import (
    bootstrap_difference,
    correlated_days,
    diebold_mariano,
    holm_adjust,
)
from rtm_forecast.splits import make_periods


def test_error_measures_on_a_hand_worked_example() -> None:
    actual = np.array([100.0, 200.0, 400.0])
    predicted = np.array([110.0, 180.0, 400.0])
    assert mae(actual, predicted) == pytest.approx(10.0)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt((100 + 400 + 0) / 3))
    assert mape(actual, predicted) == pytest.approx((10 + 10 + 0) / 3)
    assert smape(actual, predicted) == pytest.approx(100 * (2 * 10 / 210 + 2 * 20 / 380 + 0) / 3)


def test_summary_reference_and_missing_actuals() -> None:
    frame = pd.DataFrame(
        {
            "model": ["ref", "ref", "ref", "m", "m", "m"],
            "date": pd.to_datetime(["2021-01-01"] * 6),
            "block": [1, 2, 3, 1, 2, 3],
            "actual": [10.0, 20.0, np.nan, 10.0, 20.0, np.nan],
            "prediction": [12.0, 24.0, 99.0, 11.0, 22.0, 1.0],
        }
    )
    table = summarise(frame, reference="ref")
    assert table.loc["ref", "MAE"] == pytest.approx(3.0)
    assert table.loc["m", "MAE"] == pytest.approx(1.5)
    assert table.loc["m", "rMAE"] == pytest.approx(0.5)
    assert daily_mae(frame).loc["2021-01-01", "m"] == pytest.approx(1.5)


def test_periods_are_consecutive_and_disjoint() -> None:
    days = list(pd.date_range("2021-01-01", periods=30))
    periods = make_periods(days, validation_days=5, test_days=7)
    assert (len(periods.train), len(periods.validation), len(periods.test)) == (18, 5, 7)
    assert periods.train[-1] < periods.validation[0] < periods.validation[-1] < periods.test[0]
    with pytest.raises(ValueError):
        make_periods(days, validation_days=20, test_days=10)


def test_dm_test_detects_a_clear_difference_and_ignores_noise() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(100, 5, 40)
    statistic, p_value = diebold_mariano(base - 10 + rng.normal(0, 2, 40), base)
    assert statistic < 0 and p_value < 0.001
    assert diebold_mariano(base - 10, base) == (float("-inf"), 0.0)
    _, p_same = diebold_mariano(base, base + rng.normal(0, 5, 40))
    assert 0.05 < p_same < 0.95
    assert diebold_mariano(base, base) == (0.0, 0.5)


def test_bootstrap_interval_contains_the_true_difference() -> None:
    rng = np.random.default_rng(2)
    base = rng.normal(100, 5, 60)
    low, high = bootstrap_difference(base - 3 + rng.normal(0, 1, 60), base, seed=0)
    assert low < -3 < high


def _frame() -> pd.DataFrame:
    days = pd.date_range("2021-01-01", periods=6)
    rows = pd.DataFrame({"date": np.repeat(days, 4), "block": np.tile(np.arange(1, 5), 6)})
    rows["rtm_price"] = np.arange(len(rows), dtype=float)
    rows["target_observed"] = True
    rows.loc[5, "target_observed"] = False
    rows.loc[5, "rtm_price"] = np.nan
    return rows


def test_backtest_gives_each_model_only_earlier_days() -> None:
    seen = []

    def predictor(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        seen.append((train["date"].max(), test["date"].min(), len(train)))
        assert train["target_observed"].all()
        return np.zeros(len(test))

    days = list(pd.date_range("2021-01-03", periods=3))
    result = rolling_origin(_frame(), days, predictor, "zero")
    assert all(latest < first for latest, first, _ in seen)
    assert len(result) == 12 and set(result["model"]) == {"zero"}
    assert seen[0][2] == 8 - 1  # two earlier days of 4 rows, minus the unpublished one


def test_backtest_refit_every_two_days_uses_the_start_of_the_group() -> None:
    starts = []

    def predictor(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        starts.append((train["date"].max(), sorted(test["date"].unique())))
        return np.zeros(len(test))

    days = list(pd.date_range("2021-01-03", periods=4))
    rolling_origin(_frame(), days, predictor, "zero", refit_every=2)
    assert len(starts) == 2
    assert starts[0][0] == pd.Timestamp("2021-01-02")
    assert starts[1][0] == pd.Timestamp("2021-01-04")


def test_backtest_rejects_a_wrong_length() -> None:
    def predictor(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(test) - 1)

    with pytest.raises(ValueError):
        rolling_origin(_frame(), [pd.Timestamp("2021-01-03")], predictor, "bad")


def test_confidence_set_drops_a_clearly_worse_model_and_keeps_equal_ones() -> None:
    from rtm_forecast.significance import model_confidence_set

    rng = np.random.default_rng(3)
    shared = rng.normal(100, 8, 80)  # a common day effect, as in real daily losses
    losses = pd.DataFrame(
        {
            "a": shared + rng.normal(0, 1, 80),
            "b": shared + rng.normal(0, 1, 80),
            "c": shared + rng.normal(0, 1, 80),
            "bad": shared + 6 + rng.normal(0, 1, 80),
        }
    )
    result = model_confidence_set(losses, draws=2000, seed=0)
    assert not result.loc["bad", "in_set"] and result.loc["bad", "elimination_order"] == 1
    assert result.loc[["a", "b", "c"], "in_set"].all()
    same = model_confidence_set(losses[["a", "b", "c"]], draws=2000, seed=0)
    assert same["in_set"].all() and (same["elimination_order"] == 0).all()
    pair = model_confidence_set(losses[["a", "bad"]], draws=2000, seed=0)
    assert pair.loc["a", "in_set"] and pair.loc["a", "mcs_p_value"] == 1.0
    assert not pair.loc["bad", "in_set"]
    with pytest.raises(ValueError):
        model_confidence_set(losses[["a"]])


def test_holm_adjustment_on_a_hand_worked_example() -> None:
    adjusted = holm_adjust(np.array([0.04, 0.01, 0.03, 0.30]))
    # sorted 0.01, 0.03, 0.04, 0.30 times 4, 3, 2, 1, made non-decreasing: 0.04, 0.09, 0.09, 0.30
    assert adjusted == pytest.approx([0.09, 0.04, 0.09, 0.30])
    assert holm_adjust(np.array([0.6, 0.9])) == pytest.approx([1.0, 1.0])
    assert holm_adjust(np.array([0.02])) == pytest.approx([0.02])


def test_calibration_error_is_zero_for_exact_frequencies_and_large_when_overconfident() -> None:
    probability = np.array([0.25] * 4 + [0.75] * 4)
    outcome = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert expected_calibration_error(outcome, probability) == pytest.approx(0.0)
    sure = np.ones(10)
    assert expected_calibration_error(np.array([1] * 5 + [0] * 5), sure) == pytest.approx(0.5)


def test_correlated_days_make_the_accuracy_test_more_careful() -> None:
    # model A is better on average, and good and bad days come in runs of five
    difference = np.tile([-4.0, -4.0, -4.0, -4.0, -4.0, 2.0, 2.0, 2.0, 2.0, 2.0], 6)
    zero = np.zeros(len(difference))
    plain = diebold_mariano(difference, zero)
    assert diebold_mariano(difference, zero, lags=0) == plain
    assert plain[1] < diebold_mariano(difference, zero, lags=4)[1] < 0.5
    # one lag by hand: the variance of the mean also counts the covariance of neighbouring days
    n = len(difference)
    centred = difference - difference.mean()
    variance = np.var(difference, ddof=1) + float(centred[1:] @ centred[:-1]) / (n - 1)
    expected = difference.mean() / np.sqrt(variance / n) * np.sqrt((n - 1) / n)
    np.testing.assert_allclose(diebold_mariano(difference, zero, lags=1)[0], expected)


def test_each_comparison_is_repeated_with_correlated_days_counted() -> None:
    difference = np.tile([-4.0, -4.0, -4.0, -4.0, -4.0, 2.0, 2.0, 2.0, 2.0, 2.0], 6)
    other = np.full(len(difference), 100.0)
    daily = pd.DataFrame({"model": other + difference, "other": other})
    table = correlated_days(daily, "model", lags=4)
    assert table["other"].tolist() == ["other"]
    row = table.iloc[0]
    assert row["days"] == 60
    next_day = np.corrcoef(difference[1:], difference[:-1])[0, 1]
    assert row["correlation_next_day"] == pytest.approx(next_day)
    for lags in range(5):
        assert row[f"p_lags{lags}"] == diebold_mariano(other + difference, other, lags=lags)[1]
