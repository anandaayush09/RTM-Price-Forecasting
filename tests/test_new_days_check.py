import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest


def _script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "new_days_check.py"
    spec = importlib.util.spec_from_file_location("new_days_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_outcome_words_follow_the_protocol() -> None:
    outcome = _script().outcome
    assert outcome(700.0, 800.0, 0.01) == "passed"
    assert outcome(700.0, 800.0, 0.05) == "inconclusive"
    assert outcome(800.0, 800.0, 0.01) == "failed"
    assert outcome(900.0, 800.0, 0.99) == "failed"


def test_scores_use_only_blocks_where_every_forecast_exists() -> None:
    days = pd.date_range("2026-11-23", periods=3)
    frame = pd.DataFrame(
        {"date": np.repeat(days, 4), "block": np.tile(np.arange(1, 5), 3), "rtm_price": 5000.0}
    )
    frame["point"] = 5100.0
    frame["rtm_price_lag1d"] = 5300.0
    frame["rtm_price_lag7d"] = 5400.0
    frame["dam_price"] = 4500.0
    for tag, half in ((50, 20.0), (90, 200.0)):
        frame[f"lo{tag}"] = frame["point"] - half - 60.0
        frame[f"hi{tag}"] = frame["point"] + half
    frame.loc[0, "rtm_price_lag7d"] = np.nan  # the block drops out for every forecast
    frame.loc[0, "point"] = 90000.0
    scores = _script().score(frame, cap=10000.0)
    assert scores["blocks"] == 11
    assert scores["mae_model"] == pytest.approx(100.0)
    assert scores["mae_yesterday"] == pytest.approx(300.0)
    assert scores["mae_dam"] == pytest.approx(500.0)
    assert scores["inside_50"] == pytest.approx(0.0)
    assert scores["inside_90"] == pytest.approx(1.0)
    assert scores["p_vs_yesterday"] < 0.05
