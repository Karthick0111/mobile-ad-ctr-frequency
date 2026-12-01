"""Headline numbers, computed from the committed outputs so README and notebook agree.

    uv run python src/headline.py

Writes outputs/headline.csv (metric, value).

Frequency caps are read on the daily window, the unit most ad servers cap on. A
"stop" is the first exposure k at which CTR is confidently below the threshold
(estimators.stopping_point), so the cap that follows from it is k - 1.
"""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("AVAZU_OUT", ROOT / "outputs"))

WINDOW = "day"
K_COMPARE = 10          # exposure at which pooled and within-user curves are compared
COHORT = 10             # users who reach at least this many exposures that day
THRESHOLD = 0.75        # "CTR has stopped paying" = below 75% of first exposure
WITHIN_CAP = 15         # where the within-user curve has flattened (see notebook)


def main() -> None:
    pooled = pd.read_csv(OUT / f"freq_curve_{WINDOW}.csv").set_index("k")
    coh = pd.read_csv(OUT / f"freq_cohorts_{WINDOW}.csv")
    caps = pd.read_csv(OUT / f"freq_caps_{WINDOW}.csv").set_index("cap")
    stops = pd.read_csv(OUT / "freq_stops.csv")
    prof = pd.read_csv(OUT / "profile.csv", index_col=0)["value"]

    c = coh[coh.reach_at_least == COHORT].set_index("k")
    p_or, w_or = pooled.loc[K_COMPARE, "or_to_first"], c.loc[K_COMPARE, "or_to_first"]
    composition = 1 - (1 - w_or) / (1 - p_or)
    # range from the interval ends (pooled interval is tiny; cohort interval dominates)
    comp_lo = 1 - (1 - c.loc[K_COMPARE, "or_to_first_lo"]) / (1 - pooled.loc[K_COMPARE, "or_to_first_hi"])
    comp_hi = 1 - (1 - c.loc[K_COMPARE, "or_to_first_hi"]) / (1 - pooled.loc[K_COMPARE, "or_to_first_lo"])

    s = stops[(stops.window == WINDOW) & (stops.threshold == THRESHOLD)].set_index("curve")["stop_k"]
    pooled_cap = int(s["pooled"]) - 1
    within_stops = s[[f"reach >= {n}" for n in (10, 20, 50)]]

    pc, wc = caps.loc[pooled_cap], caps.loc[WITHIN_CAP]
    heavy_first = c.loc[1, "ctr"]
    all_first = pooled.loc[1, "ctr"]

    rows = {
        "impressions": prof["impressions"],
        "users_proxy": prof["distinct_user_keys"],
        "placeholder_device_id_share": prof["placeholder_device_id_share"],
        f"pooled_or_at_k{K_COMPARE}": p_or,
        f"within_user_or_at_k{K_COMPARE}": w_or,
        f"within_user_or_at_k{K_COMPARE}_lo": c.loc[K_COMPARE, "or_to_first_lo"],
        f"within_user_or_at_k{K_COMPARE}_hi": c.loc[K_COMPARE, "or_to_first_hi"],
        "composition_share_of_decline": composition,
        "composition_share_lo": comp_lo,
        "composition_share_hi": comp_hi,
        "pooled_cap": pooled_cap,
        "pooled_cap_nonclicks_removed": pc["nonclicks_removed_share"],
        "pooled_cap_clicks_lost": pc["clicks_lost_share"],
        "within_user_stops_found": int(within_stops.notna().sum()),
        "within_cap": WITHIN_CAP,
        "within_cap_nonclicks_removed": wc["nonclicks_removed_share"],
        "within_cap_clicks_lost": wc["clicks_lost_share"],
        "clicks_lost_ratio_pooled_vs_within": pc["clicks_lost"] / wc["clicks_lost"],
        "heavy_user_first_exposure_or_vs_all_first": (heavy_first / (1 - heavy_first)) / (all_first / (1 - all_first)),
    }
    out = pd.Series(rows, name="value")
    out.index.name = "metric"
    out.to_csv(OUT / "headline.csv")
    print(out.to_string())


if __name__ == "__main__":
    main()
