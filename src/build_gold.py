"""Step 3 - Gold layer.

Runs every SQL file in sql/ (in order) against the silver table with DuckDB and
saves each result as a CSV in data/gold/. These are the tables the charts, the
app and the README numbers come from.
"""
import os

import duckdb

from config import GOLD_DIR, ROOT, SQL_DIR


def connect():
    os.chdir(ROOT)  # the SQL uses paths relative to the project root
    con = duckdb.connect()
    con.execute((SQL_DIR / "00_views.sql").read_text())
    return con


def main():
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    con = connect()
    for path in sorted(SQL_DIR.glob("[0-9][0-9]_*.sql")):
        if path.name.startswith("00_"):
            continue
        df = con.execute(path.read_text()).df()
        out = GOLD_DIR / (path.stem[3:] + ".csv")
        df.to_csv(out, index=False)
        print(f"gold    {path.name:<30} -> {out.name:<28} {len(df):>4} rows")


if __name__ == "__main__":
    main()
