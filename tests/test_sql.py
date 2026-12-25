"""Each query of ``sql/`` against the same answer worked out with pandas, on a synthetic table."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from rtm_forecast import bi_export
from test_bi_export import CAP

ROOT = Path(__file__).resolve().parents[1]
DAYS = pd.date_range("2026-05-25", periods=12)  # crosses into June


def _runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_sql", ROOT / "scripts" / "run_sql.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _forecasts() -> pd.DataFrame:
    """Twelve days, three models: a noisy final model, yesterday's price and the DAM price."""
    rng = np.random.default_rng(0)
    blocks = np.arange(1, 97)
    parts = []
    previous = np.full(96, 5000.0)
    for number, day in enumerate(DAYS):
        price = np.round(
            4000 - 2000 * np.cos((blocks - 48) / 96 * 2 * np.pi) + rng.normal(0, 300, 96)
        )
        price[72 : 76 + number] = CAP  # a longer run at the cap each day
        if number == 4:
            price[10] = np.nan  # an unpublished block: the day is left out of query 06
        forecasts = {
            "cap_mixture": np.where(np.isnan(price), 4000.0, price) + rng.normal(0, 800, 96),
            "naive_yesterday": previous.copy(),
            "dam_price": np.full(96, 4500.0) + blocks,
        }
        for model, prediction in forecasts.items():
            parts.append(
                pd.DataFrame(
                    {"date": day, "block": blocks, "actual": price, "prediction": prediction}
                ).assign(model=model)
            )
        previous = np.where(np.isnan(price), previous, price)
    frame = pd.concat(parts, ignore_index=True)
    frame[["lo50", "hi50", "lo90", "hi90"]] = np.nan
    return frame.assign(period="test", evaluation="2025-26")


@pytest.fixture(scope="module")
def tables(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pd.DataFrame]:
    fact = bi_export.fact_table(_forecasts(), CAP)
    return {
        "fact_forecast": fact,
        "dim_date": bi_export.date_table(fact, frozenset({DAYS[2].date()})),
        "dim_block": bi_export.block_table(),
        "dim_model": bi_export.model_table(sorted(fact["model"].unique())),
        "dim_cap_state": bi_export.cap_state_table(),
    }


@pytest.fixture(scope="module")
def answers(
    tables: dict[str, pd.DataFrame], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, pd.DataFrame]:
    folder = tmp_path_factory.mktemp("tables")
    bi_export.write_tables(tables, folder)
    runner = _runner()
    connection = runner.connect(folder, k=16)
    return {
        path.name[:2]: connection.sql(path.read_text(encoding="utf-8")).df()
        for path in runner.queries([])
    }


def _names(tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    models = tables["dim_model"]
    return dict(zip(models["model"], models["display_name"], strict=True))


def test_there_are_six_queries_and_each_states_its_question() -> None:
    paths = _runner().queries([])
    assert [p.name[:2] for p in paths] == ["01", "02", "03", "04", "05", "06"]
    assert all(p.read_text(encoding="utf-8").startswith("-- ") for p in paths)


def test_ranking(tables: dict[str, pd.DataFrame], answers: dict[str, pd.DataFrame]) -> None:
    mae = tables["fact_forecast"].groupby("model")["abs_error"].mean().sort_values()
    got = answers["01"]
    assert list(got["display_name"]) == [_names(tables)[model] for model in mae.index]
    assert list(got["place"]) == [1, 2, 3]
    np.testing.assert_allclose(got["mae"], mae.to_numpy(), atol=0.05)


def test_relative_error(tables: dict[str, pd.DataFrame], answers: dict[str, pd.DataFrame]) -> None:
    fact = tables["fact_forecast"]
    prices = fact[fact["model"] == "dam_price"].pivot(
        index="date", columns="block", values="actual"
    )
    naive = pd.DataFrame({"naive": (prices - prices.shift(1)).abs().stack()}).dropna()
    both = fact.join(naive, on=["date", "block"], how="inner").dropna(subset=["abs_error"])
    means = both.groupby("model")[["abs_error", "naive"]].mean()
    expected = (means["abs_error"] / means["naive"]).rename(index=_names(tables))
    got = answers["02"].set_index("display_name")["relative_error"]
    np.testing.assert_allclose(got.loc[expected.index], expected, atol=0.0005)


def test_rolling_error(tables: dict[str, pd.DataFrame], answers: dict[str, pd.DataFrame]) -> None:
    fact = tables["fact_forecast"]
    daily = fact[fact["model"] == "cap_mixture"].groupby("date")["abs_error"].mean()
    got = answers["03"]
    np.testing.assert_allclose(got["day_mae"], daily, atol=0.05)
    np.testing.assert_allclose(got["mae_last_7_days"], daily.rolling("7D").mean(), atol=0.05)


def test_days_better(tables: dict[str, pd.DataFrame], answers: dict[str, pd.DataFrame]) -> None:
    fact = tables["fact_forecast"]
    daily = fact.groupby(["date", "model"])["abs_error"].mean().unstack()
    better = (daily["cap_mixture"] < daily["naive_yesterday"]).astype(float)
    days = tables["dim_date"].set_index("date")
    kind = pd.Series("working day", index=days.index)
    kind[days["weekday"] >= 5] = "weekend"
    kind[days["is_holiday"]] = "holiday"
    got = answers["04"].set_index(["grouped_by", "label"])
    for grouped_by, labels in (("month", days["month_label"]), ("kind of day", kind)):
        expected = better.groupby(labels.loc[better.index]).agg(["size", "mean"])
        mine = got.loc[grouped_by].loc[expected.index]
        np.testing.assert_array_equal(mine["days"], expected["size"])
        np.testing.assert_allclose(mine["share_better"], expected["mean"], atol=0.0005)


def test_longest_cap_run(tables: dict[str, pd.DataFrame], answers: dict[str, pd.DataFrame]) -> None:
    fact = tables["fact_forecast"]
    one = fact[fact["model"] == "dam_price"].sort_values(["date", "block"])
    capped = one["actual_at_cap"].fillna(False).astype(bool)
    run = (~capped).cumsum()
    lengths = (
        one[capped].groupby(run[capped]).agg(start=("date", "first"), blocks=("block", "size"))
    )
    expected = lengths.groupby(lengths["start"].dt.to_period("M").dt.start_time)["blocks"].max()
    got = answers["05"]
    assert list(got["month"]) == list(expected.index)
    np.testing.assert_array_equal(got["longest_run_blocks"], expected)
    np.testing.assert_allclose(got["hours"], expected / 4)


def test_flexible_load_equals_the_python_that_the_report_uses(
    tables: dict[str, pd.DataFrame], answers: dict[str, pd.DataFrame]
) -> None:
    costs = bi_export.flexible_load_cost(tables["fact_forecast"], 16, "buy")
    expected = bi_export.value_summary(costs).set_index("model").rename(index=_names(tables))
    got = answers["06"].set_index("display_name").loc[expected.index]
    np.testing.assert_array_equal(got["days"], expected["days"])
    np.testing.assert_allclose(got["price_paid"], expected["chosen"], atol=0.05)
    np.testing.assert_allclose(got["flat_price"], expected["flat"], atol=0.05)
    np.testing.assert_allclose(got["share_of_saving"], expected["value_captured"], atol=0.0005)
    assert got["days"].iloc[0] == len(DAYS) - 1
