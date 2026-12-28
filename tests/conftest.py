from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rtm_forecast.config import DataParams, load_data_params
from rtm_forecast.ingest import BLOCKS_PER_DAY, MISSING_TOKEN, clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
PRICES = ROOT / "data" / "raw" / "price_data.csv"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "needs_files(*paths): skip when a file that is not in the repository is missing"
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    for mark in item.iter_markers("needs_files"):
        missing = [path for path in mark.args if not (ROOT / path).exists()]
        if missing:
            pytest.skip(f"not in the repository (see docs/data_card.md): {', '.join(missing)}")


def _stand_in() -> pd.DataFrame:
    """Made-up values in the layout of the price file, on its days, for tests of behaviour."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2020-10-01", "2021-01-19")
    rows = len(days) * BLOCKS_PER_DAY
    block = np.tile(np.arange(1, BLOCKS_PER_DAY + 1), len(days))
    shape = 1 + 0.3 * np.sin(2 * np.pi * block / BLOCKS_PER_DAY)

    def column(level: float, spread: float = 0.15) -> list[str]:
        return [f"{value:.2f}" for value in level * shape * rng.lognormal(0.0, spread, rows)]

    table = pd.DataFrame(
        {
            "Date": np.repeat(days.strftime("%d-%m-%Y"), BLOCKS_PER_DAY),
            "TimeblockId": block.astype(str),
            "DAM_Price": column(3000),
            "RTM_Price": column(3000),
            "RTM_Purchase_Bid": column(1500),
            "RTM_Selling_Bid": column(3000),
            "DAM_Purchase_Bid": column(9000),
            "DAM_Selling_Bid": column(11000),
            "Demand": column(150000, 0.03),
        }
    )
    gap = slice(5 * BLOCKS_PER_DAY + 6, 5 * BLOCKS_PER_DAY + 8)
    table.loc[gap.start : gap.stop, ["RTM_Price", "RTM_Purchase_Bid", "RTM_Selling_Bid"]] = (
        MISSING_TOKEN
    )
    return table


@pytest.fixture(scope="session")
def params() -> DataParams:
    return load_data_params(ROOT / "params.yaml")


@pytest.fixture(scope="session")
def raw_table() -> pd.DataFrame:
    """The price file where it is present, and the made-up stand-in where it is not."""
    return load_raw(PRICES) if PRICES.exists() else _stand_in()


@pytest.fixture(scope="session")
def clean_table(raw_table: pd.DataFrame) -> pd.DataFrame:
    return clean(raw_table)
