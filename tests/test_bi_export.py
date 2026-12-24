from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rtm_forecast import bi_export
from rtm_forecast.cli import main

ROOT = Path(__file__).resolve().parents[1]
CAP = 10000.0
DAYS = pd.date_range("2026-06-01", periods=3)


def _prices() -> pd.DataFrame:
    """Three days of 96 blocks: cheap at midday, the cap in the evening of the third day."""
    blocks = np.arange(1, 97)
    rows = []
    for number, day in enumerate(DAYS):
        price = 4000 + 2000 * np.cos((blocks - 48) / 96 * 2 * np.pi) * -1 + 10 * number
        if number == 2:
            price[72:80] = CAP
        rows.append(pd.DataFrame({"date": day, "block": blocks, "actual": price}))
    return pd.concat(rows, ignore_index=True)


def _predictions() -> pd.DataFrame:
    prices = _prices()
    perfect = prices.assign(prediction=prices["actual"], model="cap_mixture")
    flat = prices.assign(prediction=5000.0, model="naive_yesterday")
    reversed_ = prices.assign(prediction=-prices["actual"], model="dam_price")
    frame = pd.concat([perfect, flat, reversed_], ignore_index=True)
    frame[["lo50", "hi50", "lo90", "hi90"]] = np.nan
    final = frame["model"] == "cap_mixture"
    for name, shift in (("lo50", -100), ("hi50", 100), ("lo90", -300), ("hi90", 300)):
        frame.loc[final, name] = frame.loc[final, "prediction"] + shift
    return frame.assign(period="test", evaluation="2025-26")


def test_fact_table_has_one_row_per_day_block_and_model() -> None:
    fact = bi_export.fact_table(_predictions(), CAP)

    assert len(fact) == 3 * 96 * 3
    assert not fact.duplicated(["evaluation", "model", "date", "block"]).any()
    assert (fact["abs_error"] >= 0).all()
    ranks = fact.groupby(["model", "date"])["rank_in_day"].agg(["min", "max", "nunique"])
    assert (ranks["min"] == 1).all() and (ranks["max"] == 96).all()
    assert (ranks["nunique"] == 96).all()


def test_cap_state_of_the_final_model_is_shared_by_every_model() -> None:
    fact = bi_export.fact_table(_predictions(), CAP)
    evening = fact[(fact["date"] == DAYS[2]) & fact["block"].between(73, 80)]

    assert (evening["cap_state"] == 3).all()
    assert evening["actual_at_cap"].all()
    assert set(evening["model"]) == {"cap_mixture", "naive_yesterday", "dam_price"}


def test_ties_in_the_forecast_go_to_the_earlier_block() -> None:
    fact = bi_export.fact_table(_predictions(), CAP)
    flat = fact[(fact["model"] == "naive_yesterday") & (fact["date"] == DAYS[0])]

    assert (flat["rank_in_day"] == flat["block"]).all()


def test_rejects_a_repeated_forecast() -> None:
    frame = _predictions()
    with pytest.raises(ValueError, match="repeated"):
        bi_export.fact_table(pd.concat([frame, frame.head(1)]), CAP)


@pytest.mark.parametrize("k", [1, 16, 24, 48])
def test_flexible_load_cost_is_between_perfect_foresight_and_the_worst_choice(k: int) -> None:
    fact = bi_export.fact_table(_predictions(), CAP)
    costs = bi_export.flexible_load_cost(fact, k).set_index(["model", "date"])

    assert (costs["oracle"] <= costs["chosen"] + 1e-9).all()
    perfect = costs.loc["cap_mixture"]
    assert np.allclose(perfect["chosen"], perfect["oracle"])
    worst = costs.loc["dam_price"]
    assert (worst["chosen"] >= worst["flat"]).all()


def test_value_captured_is_one_for_a_perfect_forecast_and_below_zero_for_a_reversed_one() -> None:
    fact = bi_export.fact_table(_predictions(), CAP)
    summary = bi_export.value_summary(bi_export.flexible_load_cost(fact, 24)).set_index("model")

    assert summary.loc["cap_mixture", "value_captured"] == pytest.approx(1.0)
    assert (summary["value_captured"].loc[["dam_price"]] < 0).all()
    assert summary.loc["cap_mixture", "days"] == 3


def test_days_without_every_price_are_left_out_of_the_cost() -> None:
    frame = _predictions()
    frame.loc[(frame["date"] == DAYS[1]) & (frame["block"] == 5), "actual"] = np.nan
    fact = bi_export.fact_table(frame, CAP)

    costs = bi_export.flexible_load_cost(fact, 24)
    days = bi_export.date_table(fact, frozenset())

    assert set(costs["date"]) == {DAYS[0], DAYS[2]}
    assert days.set_index("date")["complete_day"].tolist() == [True, False, True]


def test_block_table_covers_the_day() -> None:
    blocks = bi_export.block_table()

    assert len(blocks) == 96
    assert blocks.loc[0, "start_time"] == "00:00" and blocks.loc[95, "start_time"] == "23:45"
    assert blocks.set_index("block").loc[49, "day_band"] == "solar hours"
    assert set(blocks["day_band"]) == {"night", "morning", "solar hours", "evening"}
    ordered = blocks.drop_duplicates("day_band").sort_values("band_order")["day_band"].tolist()
    assert ordered == ["night", "morning", "solar hours", "evening"]


def test_rejects_k_outside_the_day() -> None:
    fact = bi_export.fact_table(_predictions(), CAP)
    with pytest.raises(ValueError):
        bi_export.flexible_load_cost(fact, 0)


def test_export_command_writes_the_tables(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    frame = _predictions()
    for model, part in frame.groupby("model"):
        part.assign(fold=1)[
            ["date", "block", "actual", "prediction", "model", "fold", "period"]
        ].to_parquet(results / f"predictions_{model}.parquet", index=False)
    frame[frame["model"] == "cap_mixture"][
        ["date", "block", "actual", "lo50", "hi50", "lo90", "hi90"]
    ].assign(fold=1, period="test").to_parquet(results / "intervals_cap_mixture.parquet")
    out = tmp_path / "bi"

    main(
        ["export-bi", "--params", str(ROOT / "params.yaml"), "--results", str(results)]
        + ["--out", str(out), "--k", "24"]
    )

    names = {path.stem for path in out.glob("*.parquet")}
    assert names == {"fact_forecast", "dim_date", "dim_block", "dim_model", "dim_cap_state"}
    assert len(pd.read_parquet(out / "fact_forecast.parquet")) == 3 * 96 * 3
    check = pd.read_csv(out / "flexible_load_check.csv")
    assert set(check["side"]) == {"buy", "sell"}
    final = check[check["model"] == "cap_mixture"]
    assert final["value_captured"].tolist() == pytest.approx([1.0, 1.0])


def test_export_command_needs_a_source(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["export-bi", "--params", str(ROOT / "params.yaml"), "--out", str(tmp_path)])


def test_holdout_loader_turns_the_reference_columns_into_models(tmp_path: Path) -> None:
    prices = _prices()
    loop = prices.rename(columns={"actual": "rtm_price"}).assign(
        point=prices["actual"],
        lo50=np.nan,
        hi50=np.nan,
        lo90=np.nan,
        hi90=np.nan,
        state=np.nan,
        rtm_price_lag1d=5000.0,
        rtm_price_lag7d=5100.0,
        dam_price=prices["actual"] + 50,
    )
    loop.to_parquet(tmp_path / "holdout_forecasts.parquet", index=False)
    prices.assign(prediction=4500.0, model="catboost").to_parquet(
        tmp_path / "predictions_catboost.parquet", index=False
    )

    frame = bi_export.load_holdout_predictions(tmp_path)

    assert set(frame["model"]) == {
        "cap_mixture",
        "naive_yesterday",
        "naive_lastweek",
        "dam_price",
        "catboost",
    }
    assert (frame["evaluation"] == "holdout").all() and len(frame) == 5 * 3 * 96
    fact = bi_export.fact_table(frame, CAP)
    assert fact["cap_state"].isna().all()


@pytest.mark.parametrize("k", [1, 16, 48])
def test_selling_is_between_perfect_foresight_and_the_worst_choice(k: int) -> None:
    fact = bi_export.fact_table(_predictions(), CAP)
    costs = bi_export.flexible_load_cost(fact, k, "sell").set_index(["model", "date"])

    assert (costs["oracle"] >= costs["chosen"] - 1e-9).all()
    assert np.allclose(costs.loc["cap_mixture"]["chosen"], costs.loc["cap_mixture"]["oracle"])
    assert (costs.loc["dam_price"]["chosen"] <= costs.loc["dam_price"]["flat"]).all()


def test_value_captured_of_selling_is_one_for_a_perfect_forecast() -> None:
    fact = bi_export.fact_table(_predictions(), CAP)
    summary = bi_export.value_summary(bi_export.flexible_load_cost(fact, 24, "sell"))

    final = summary[summary["model"] == "cap_mixture"]
    assert final["value_captured"].iloc[0] == pytest.approx(1.0)
    assert (summary[summary["model"] == "dam_price"]["value_captured"] < 0).all()


def test_forecasts_at_the_cap_are_ranked_by_their_lower_interval_ends() -> None:
    """Two blocks forecast at the cap: the one with the higher lower end comes first, although
    it is the later block."""
    frame = _predictions()
    final = (frame["model"] == "cap_mixture") & (frame["date"] == DAYS[0])
    frame.loc[final, "prediction"] = 5000.0
    for block, low in ((10, 9000.0), (20, 9500.0)):
        row = final & (frame["block"] == block)
        frame.loc[row, ["prediction", "lo90", "lo50"]] = [CAP, low, low]
    fact = bi_export.fact_table(frame, CAP)
    ranks = fact[(fact["model"] == "cap_mixture") & (fact["date"] == DAYS[0])].set_index("block")

    assert ranks.loc[20, "rank_high_in_day"] == 1
    assert ranks.loc[10, "rank_high_in_day"] == 2


def test_rejects_an_unknown_side() -> None:
    fact = bi_export.fact_table(_predictions(), CAP)
    with pytest.raises(ValueError, match="side"):
        bi_export.flexible_load_cost(fact, 8, "hold")


def _window_files(folder: Path, days: int) -> None:
    """Forecasts of the final model whose raw intervals are far too narrow, for ``days`` days."""
    blocks = np.arange(1, 97)
    rows = []
    for number, day in enumerate(pd.date_range("2026-03-01", periods=days)):
        wiggle = 100 * np.sin(blocks + number)
        rows.append(
            pd.DataFrame(
                {"date": day, "block": blocks, "actual": 4000 + wiggle, "prediction": 4000.0}
            )
        )
    frame = pd.concat(rows, ignore_index=True).assign(model="cap_mixture", fold=1, period="test")
    frame.to_parquet(folder / "predictions_cap_mixture.parquet", index=False)
    frame[["date", "block", "actual"]].assign(
        lo50=3995.0, hi50=4005.0, lo90=3990.0, hi90=4010.0, fold=1, period="test"
    ).to_parquet(folder / "intervals_cap_mixture.parquet", index=False)


def test_window_loader_publishes_the_corrected_intervals(tmp_path: Path) -> None:
    _window_files(tmp_path, 20)

    frame = bi_export.load_window_predictions(tmp_path, CAP)

    days = sorted(frame["date"].unique())
    early = frame[frame["date"] < days[14]]
    late = frame[frame["date"] >= days[15]]
    # too few earlier days to learn a margin: no corrected interval, but the state is known
    assert early[["lo90", "hi90"]].isna().all().all()
    assert (early["state"] == 0).all()
    # the raw ends are 10 and 20 wide while the prices move by up to 100: the margin widens them
    assert (late["hi90"] - late["lo90"] > 100).all()
    assert (late["lo90"] <= late["lo50"]).all() and (late["hi50"] <= late["hi90"]).all()


def test_the_state_comes_from_the_raw_ends_not_the_corrected_ones(tmp_path: Path) -> None:
    frame = bi_export.load_holdout_predictions(_holdout_folder(tmp_path, state=1.0))
    fact = bi_export.fact_table(frame, CAP)
    final = fact[(fact["model"] == "cap_mixture") & (fact["actual"] < CAP - 1000)]

    # the corrected upper end of the 90 percent interval is below the cap, the model's state is 1
    assert len(final) > 0 and (final["hi90"] < CAP).all()
    assert (final["cap_state"] == 1).all()


def _holdout_folder(folder: Path, state: float) -> Path:
    prices = _prices()
    loop = prices.rename(columns={"actual": "rtm_price"}).assign(
        point=prices["actual"],
        lo50=prices["actual"] - 100,
        hi50=prices["actual"] + 100,
        lo90=prices["actual"] - 300,
        hi90=prices["actual"] + 300,
        state=state,
        rtm_price_lag1d=5000.0,
        rtm_price_lag7d=5100.0,
        dam_price=prices["actual"] + 50,
    )
    loop.to_parquet(folder / "holdout_forecasts.parquet", index=False)
    return folder
