"""Convert Kaggle's train.gz (Avazu, ~40M rows) to Parquet with a real timestamp.

    uv run python src/prepare.py

Reads data/raw/train.gz, writes data/interim/train.parquet. Both are gitignored:
Kaggle competition data is not redistributable, so download it yourself from
https://www.kaggle.com/c/avazu-ctr-prediction/data after accepting the rules.
"""

import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("AVAZU_RAW", ROOT / "data/raw/train.gz"))
OUT = Path(os.environ.get("AVAZU_PARQUET", ROOT / "data/interim/train.parquet"))

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.sql(f"SET temp_directory = '{ROOT / 'data/interim/tmp'}'")
    con.sql(f"""
    COPY (
        SELECT * REPLACE (strptime(CAST(hour AS VARCHAR), '%y%m%d%H') AS hour,
                          CAST(click AS TINYINT) AS click)
        FROM read_csv('{RAW}', header = true, all_varchar = true)
    ) TO '{OUT}' (FORMAT parquet, COMPRESSION zstd)
    """)
    print(con.sql(f"SELECT count(*) AS rows, min(hour), max(hour), avg(click) FROM '{OUT}'"))
