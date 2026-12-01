"""Profile the Avazu click log and measure CTR drivers.

    uv run python src/profile_drivers.py

Writes outputs/profile.csv and outputs/ctr_drivers.csv.
"""

import sys
import os
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimators import ctr_table  # noqa: E402
from exposures import PLACEHOLDER_DEVICE_ID, USER_KEY_SQL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PQ = Path(os.environ.get("AVAZU_PARQUET", ROOT / "data/interim/train.parquet"))
OUT = Path(os.environ.get("AVAZU_OUT", ROOT / "outputs"))

# Avazu's in-app impressions carry this site_id (and the app placeholder below on
# mobile-web impressions); checked in the profile rather than assumed.
SITE_PLACEHOLDER = "85f751fd"
APP_PLACEHOLDER = "ecad2386"
TOP_CATEGORIES = 6


def main() -> None:
    con = duckdb.connect()
    con.sql(f"CREATE VIEW t AS SELECT * FROM '{PQ}'")

    prof = con.sql(f"""
    SELECT count(*)                                   AS impressions,
           sum(click)                                 AS clicks,
           avg(click)                                 AS ctr,
           min(hour)                                  AS first_hour,
           max(hour)                                  AS last_hour,
           count(DISTINCT CAST(hour AS DATE))         AS days,
           avg((device_id = '{PLACEHOLDER_DEVICE_ID}')::INT) AS placeholder_device_id_share,
           count(DISTINCT device_id)                  AS distinct_device_ids,
           count(DISTINCT {USER_KEY_SQL})             AS distinct_user_keys,
           avg((site_id = '{SITE_PLACEHOLDER}')::INT) AS app_traffic_share,
           avg((site_id = '{SITE_PLACEHOLDER}' AND app_id = '{APP_PLACEHOLDER}')::INT) AS both_placeholders_share,
           avg((site_id <> '{SITE_PLACEHOLDER}' AND app_id <> '{APP_PLACEHOLDER}')::INT) AS neither_placeholder_share,
           count(DISTINCT id)                         AS distinct_ids
    FROM t
    """).df().T.rename(columns={0: "value"})
    prof.index.name = "metric"
    prof.to_csv(OUT / "profile.csv")
    print(prof)

    dims = {
        "traffic_type": f"CASE WHEN site_id = '{SITE_PLACEHOLDER}' THEN 'App' ELSE 'Mobile site' END",
        "device_type": "device_type",
        "device_conn_type": "device_conn_type",
        "banner_pos": "banner_pos",
        "hour_of_day_utc": "lpad(CAST(hour(hour) AS VARCHAR), 2, '0')",
        "weekday": "strftime(hour, '%u-%a')",
        "app_category": "app_category",
        "site_category": "site_category",
    }
    # Categories are benchmarked against their own traffic type (an app category vs all
    # app traffic), otherwise every app category looks "below average" only because
    # app traffic as a whole has lower CTR.
    base = {"app_category": f"site_id = '{SITE_PLACEHOLDER}'",
            "site_category": f"site_id <> '{SITE_PLACEHOLDER}'"}
    parts = []
    for name, expr in dims.items():
        where = base.get(name, "TRUE")
        benchmark = con.sql(f"SELECT avg(click) FROM t WHERE {where}").fetchall()[0][0]
        g = con.sql(f"""
            SELECT {expr} AS level, count(*) AS impressions, sum(click) AS clicks,
                   count(DISTINCT CAST(hour AS DATE)) AS days
            FROM t WHERE {where} GROUP BY 1 ORDER BY impressions DESC
        """).df()
        if name in ("app_category", "site_category") and len(g) > TOP_CATEGORIES:
            top, rest = g.iloc[:TOP_CATEGORIES], g.iloc[TOP_CATEGORIES:]
            g = pd.concat([top, pd.DataFrame([{
                "level": f"other ({len(rest)} categories)",
                "impressions": rest.impressions.sum(), "clicks": rest.clicks.sum(), "days": None,
            }])], ignore_index=True)
        # Share of impressions (for the materiality floor) is within the dimension's base
        t = ctr_table(g, benchmark)
        t.insert(1, "benchmark", {"app_category": "App CTR", "site_category": "Mobile site CTR"}.get(name, "Overall CTR"))
        t.insert(2, "benchmark_ctr", benchmark)
        t.insert(0, "dimension", name)
        parts.append(t)
    drivers = pd.concat(parts, ignore_index=True)
    drivers.to_csv(OUT / "ctr_drivers.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(drivers[["dimension", "level", "impressions", "share_of_impressions", "ctr",
                       "ctr_lo", "ctr_hi", "odds_ratio", "significant", "material"]])


if __name__ == "__main__":
    main()
