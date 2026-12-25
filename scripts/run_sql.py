"""Run the queries of ``sql/`` on the report tables with DuckDB.

    uv run rtm-forecast export-bi --results DIR --holdout DIR     writes the tables first
    uv run python scripts/run_sql.py                              all queries
    uv run python scripts/run_sql.py 06 --k 24                    one of them

The tables hold prices per block, so they stay out of the repository (see the data card).
"""

import argparse
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql"
TABLES = ["fact_forecast", "dim_date", "dim_block", "dim_model", "dim_cap_state"]


def connect(tables: Path, k: int = 16) -> duckdb.DuckDBPyConnection:
    """A database in memory with one view per table file in ``tables``."""
    connection = duckdb.connect()
    for name in TABLES:
        path = tables / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run rtm-forecast export-bi")
        quoted = path.as_posix().replace("'", "''")
        connection.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{quoted}')")
    connection.execute(f"SET VARIABLE k = {int(k)}")
    return connection


def queries(names: list[str]) -> list[Path]:
    """The query files whose name starts with one of ``names`` (all of them if none is given)."""
    found = sorted(SQL.glob("*.sql"))
    if names:
        found = [p for p in found if p.name.startswith(tuple(names))]
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="start of the file name, such as 06")
    parser.add_argument("--tables", type=Path, default=ROOT / "data" / "processed" / "bi")
    parser.add_argument("--k", type=int, default=16, help="flexible blocks a day (query 06)")
    args = parser.parse_args()
    connection = connect(args.tables, args.k)
    for path in queries(args.names):
        text = path.read_text(encoding="utf-8")
        print(f"\n===== {path.name} =====")
        print(connection.sql(text).df().to_string(index=False))


if __name__ == "__main__":
    main()
