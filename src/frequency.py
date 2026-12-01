"""Frequency curve, frequency-cap trade-off and the composition check.

    uv run python src/frequency.py

Numbers each user's impressions in time order (see exposures.py for the user proxy
and the tie rule), then writes to outputs/:
  freq_curve_{all,day}.csv          CTR by exposure number (k <= 100), with intervals
  freq_curve_by_segment.csv         the same, split by user-key type and first-seen day
  freq_cohorts_{all,day}.csv        composition check: curves within users reaching N+
  freq_caps_{all,day}.csv           what each cap would remove (impressions, clicks)
  freq_stops.csv                    exposure at which CTR falls below X% of exposure 1
  freq_cohorts_checks.csv           composition curves adjusted for date-hour CTR, and
                                    split by user-key type (device_id vs ip + model)
"""

import sys
import os
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimators import cap_impact, cohort_curves, frequency_curve, stopping_point  # noqa: E402
from exposures import (  # noqa: E402
    PLACEHOLDER_DEVICE_ID,
    cohort_cells_from_numbered,
    curve_from_numbered,
    numbered_sql,
)

ROOT = Path(__file__).resolve().parents[1]
PQ = Path(os.environ.get("AVAZU_PARQUET", ROOT / "data/interim/train.parquet"))
DB = Path(os.environ.get("AVAZU_DB", ROOT / "data/interim/frequency.duckdb"))
OUT = Path(os.environ.get("AVAZU_OUT", ROOT / "outputs"))

PLOT_K = 100
REACH_LEVELS = [2, 5, 10, 20, 50]
THRESHOLDS = [0.9, 0.85, 0.8, 0.75, 0.5]
CAPS = list(range(1, 31)) + [40, 50, 75, 100]


def build(con: duckdb.DuckDBPyConnection, window: str) -> None:
    con.sql(f"""
    CREATE OR REPLACE TABLE numbered_{window} AS
    SELECT id, click, hour, k, n_total, user_key,
           CASE WHEN device_id <> '{PLACEHOLDER_DEVICE_ID}' THEN 'device_id'
                ELSE 'ip_plus_model' END AS key_type,
           min(CAST(hour AS DATE)) OVER (PARTITION BY user_key) AS first_day
    FROM ({numbered_sql(f"'{PQ}'", window)})
    """)


def main() -> None:
    con = duckdb.connect(str(DB))
    con.sql(f"SET temp_directory = '{ROOT / 'data/interim/tmp'}'")
    first_date = con.sql(f"SELECT min(CAST(hour AS DATE)) FROM '{PQ}'").fetchall()[0][0]
    stops, seg_parts, check_parts = [], [], []
    for window in ["all", "day"]:
        tbl = f"numbered_{window}"
        if tbl not in {r[0] for r in con.sql("SHOW TABLES").fetchall()}:
            print("building", tbl)
            build(con, window)

        full = frequency_curve(con.sql(curve_from_numbered(tbl)).df())
        full[full.k <= PLOT_K].to_csv(OUT / f"freq_curve_{window}.csv", index=False)

        caps = pd.DataFrame([cap_impact(full, c) for c in CAPS])
        caps.to_csv(OUT / f"freq_caps_{window}.csv", index=False)

        cells = con.sql(cohort_cells_from_numbered(tbl, max_k=max(REACH_LEVELS))).df()
        coh = cohort_curves(cells, REACH_LEVELS)
        coh.to_csv(OUT / f"freq_cohorts_{window}.csv", index=False)

        for th in THRESHOLDS:
            stops.append({"window": window, "curve": "pooled", "threshold": th,
                          "stop_k": stopping_point(full, th)})
            for n in REACH_LEVELS:
                stops.append({"window": window, "curve": f"reach >= {n}", "threshold": th,
                              "stop_k": stopping_point(coh[coh.reach_at_least == n], th)})

        segments = {
            "key: device_id": "key_type = 'device_id'",
            "key: ip + model": "key_type = 'ip_plus_model'",
            "first seen after day 2": f"first_day >= DATE '{first_date}' + 2",
        }
        for label, where in segments.items():
            cur = frequency_curve(con.sql(curve_from_numbered(tbl, where)).df())
            cur = cur[cur.k <= PLOT_K].copy()
            cur.insert(0, "segment", label)
            cur.insert(0, "window", window)
            seg_parts.append(cur)
            for th in THRESHOLDS:
                stops.append({"window": window, "curve": label, "threshold": th,
                              "stop_k": stopping_point(cur, th)})

        # Checks on the within-user curve. (1) Calendar: a user's first exposure falls
        # earlier in the window than their tenth, so a CTR drift across days could pose
        # as fatigue; compare observed clicks with the CTR of each impression's
        # date-hour. (2) Identity: repeat the cohort curves separately for real
        # device_ids and for the ip + model proxy.
        cells = con.sql(f"""
            WITH h AS (SELECT hour, avg(click) AS e FROM {tbl} GROUP BY hour)
            SELECT least(n_total, {max(REACH_LEVELS) + 1}) AS n_total, k, key_type,
                   count(*) AS impressions, sum(click) AS clicks, sum(e) AS expected
            FROM {tbl} JOIN h USING (hour) WHERE k <= {max(REACH_LEVELS)} GROUP BY ALL
        """).df()
        for n in REACH_LEVELS[1:]:
            sub = cells[(cells.n_total >= n) & (cells.k <= n)]
            g = sub.groupby("k", as_index=False)[["impressions", "clicks", "expected"]].sum()
            g["oe_rel_to_first"] = (g.clicks / g.expected) / (g.clicks.iloc[0] / g.expected.iloc[0])
            g["ctr_rel_to_first"] = (g.clicks / g.impressions) / (g.clicks.iloc[0] / g.impressions.iloc[0])
            g.insert(0, "reach_at_least", n)
            g.insert(0, "check", "date-hour adjusted")
            g.insert(0, "window", window)
            check_parts.append(g)
            for kt in ["device_id", "ip_plus_model"]:
                kk = cells[cells.key_type == kt].groupby(["n_total", "k"], as_index=False)[["impressions", "clicks"]].sum()
                c = cohort_curves(kk, [n])
                c.insert(0, "check", f"key: {kt}")
                c.insert(0, "window", window)
                check_parts.append(c)

        users = con.sql(f"""SELECT count(DISTINCT user_key) AS users,
                            quantile_cont(n_total, [0.5, 0.9, 0.99]) AS q
                            FROM {tbl} WHERE k = 1""").df()
        print(window, users.to_dict("records"))
        with pd.option_context("display.width", 200):
            print(full.head(25)[["k", "impressions", "ctr", "rel_to_first", "or_to_first",
                                 "or_to_first_lo", "or_to_first_hi"]])
            print(caps.head(20))

    pd.concat(seg_parts).to_csv(OUT / "freq_curve_by_segment.csv", index=False)
    pd.concat(check_parts).to_csv(OUT / "freq_cohorts_checks.csv", index=False)
    stops = pd.DataFrame(stops)
    stops.to_csv(OUT / "freq_stops.csv", index=False)
    print(stops.to_string())


if __name__ == "__main__":
    main()
