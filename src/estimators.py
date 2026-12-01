"""Estimators used by the analysis: CTR intervals, materiality, the frequency curve
and the frequency-cap trade-off.

Everything here works on small aggregated pandas frames (counts of impressions and
clicks), so it can be tested on synthetic data where the answer is known. The heavy
lifting over the 40M-row file happens in DuckDB (src/analysis.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

Z95 = stats.norm.ppf(0.975)


def wilson_ci(clicks, n, z: float = Z95):
    """Wilson score interval for a binomial proportion. Vectorised; returns (lo, hi)."""
    clicks = np.asarray(clicks, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = clicks / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def odds(p):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore"):  # an upper bound of exactly 1 has infinite odds
        return p / (1 - p)


def ctr_table(
    df: pd.DataFrame,
    overall_ctr: float,
    material_rel: float = 0.10,
    min_share: float = 0.01,
) -> pd.DataFrame:
    """CTR by segment with a 95% interval and a materiality flag.

    df needs columns `impressions` and `clicks` (one row per segment).

    A segment is *significant* when its interval excludes the overall CTR. It is
    *material* when, in addition, its relative CTR differs from overall by at least
    `material_rel` and it carries at least `min_share` of impressions. With 40M rows
    almost everything is significant, so materiality is the filter that matters.

    Relative CTR is measured as an odds ratio. Avazu subsampled clicks and non-clicks
    at different rates; if those rates are constant, the odds ratio is unchanged by the
    sampling, and when true CTR is small it approximates the true CTR ratio. The plain
    ratio of sampled CTRs (`ctr_ratio`) is kept for reference.
    """
    out = df.copy()
    out["ctr"] = out["clicks"] / out["impressions"]
    out["ctr_lo"], out["ctr_hi"] = wilson_ci(out["clicks"], out["impressions"])
    out["share_of_impressions"] = out["impressions"] / out["impressions"].sum()
    out["ctr_ratio"] = out["ctr"] / overall_ctr
    out["odds_ratio"] = odds(out["ctr"]) / odds(overall_ctr)
    out["odds_ratio_lo"] = odds(out["ctr_lo"]) / odds(overall_ctr)
    out["odds_ratio_hi"] = odds(out["ctr_hi"]) / odds(overall_ctr)
    out["lift_vs_overall"] = out["odds_ratio"] - 1
    out["significant"] = (out["ctr_lo"] > overall_ctr) | (out["ctr_hi"] < overall_ctr)
    out["material"] = (
        out["significant"]
        & (out["lift_vs_overall"].abs() >= material_rel)
        & (out["share_of_impressions"] >= min_share)
    )
    return out


def frequency_curve(df: pd.DataFrame) -> pd.DataFrame:
    """CTR by exposure number.

    df: one row per exposure number `k` with `impressions` and `clicks` (impressions
    that were some user's k-th). Each user contributes at most one impression to a
    given k, so observations within a row are independent across users and a
    binomial interval per row is appropriate.
    """
    out = df.sort_values("k").reset_index(drop=True).copy()
    out["ctr"] = out["clicks"] / out["impressions"]
    out["ctr_lo"], out["ctr_hi"] = wilson_ci(out["clicks"], out["impressions"])
    first = out.loc[out["k"] == out["k"].min(), "ctr"].iloc[0]
    out["rel_to_first"] = out["ctr"] / first
    # Subsampling-robust version (see ctr_table): odds ratio vs the first exposure.
    # The first exposure has by far the most impressions, so its own uncertainty is
    # negligible next to that of later exposures.
    out["or_to_first"] = odds(out["ctr"]) / odds(first)
    out["or_to_first_lo"] = odds(out["ctr_lo"]) / odds(first)
    out["or_to_first_hi"] = odds(out["ctr_hi"]) / odds(first)
    return out


def stopping_point(
    curve: pd.DataFrame, threshold: float, sustained: int = 3, scale: str = "odds"
) -> int | None:
    """First exposure k at which CTR is confidently below `threshold` x first-exposure CTR.

    "Confidently" means the upper 95% bound is below the line, and it stays below for
    `sustained` consecutive exposure numbers, so a single noisy dip does not set a cap.
    scale="odds" compares odds ratios (robust to Avazu's click/non-click subsampling);
    scale="ctr" compares plain CTR ratios. Returns None if the curve never gets there.
    """
    c = curve.sort_values("k").reset_index(drop=True)
    if c.empty:
        return None
    p1 = c["ctr"].iloc[0]
    if scale == "ctr":
        line = threshold * p1
    else:
        o = threshold * p1 / (1 - p1)
        line = o / (1 + o)
    below = (c["ctr_hi"] < line).to_numpy()
    for i in range(len(c) - sustained + 1):
        if below[i : i + sustained].all():
            return int(c["k"].iloc[i])
    return None


def cap_impact(curve: pd.DataFrame, cap: int) -> dict:
    """What a frequency cap of `cap` would remove: impressions beyond the cap and the
    clicks they carried (the worst case for lost clicks, assuming none would be
    recovered elsewhere), plus the CTR of what is kept vs what is removed.

    `nonclicks_removed_share` is the subsampling-robust estimate of the share of real
    impressions removed: if non-clicks were sampled at a constant rate, their share is
    unchanged by the sampling, and when true CTR is small almost every real impression
    is a non-click. `clicks_lost_share` is likewise unchanged by a constant click rate.
    """
    c = curve
    removed = c["k"] > cap
    imp, clk = c["impressions"].sum(), c["clicks"].sum()
    r_imp, r_clk = c.loc[removed, "impressions"].sum(), c.loc[removed, "clicks"].sum()
    kept_imp, kept_clk = imp - r_imp, clk - r_clk
    return {
        "cap": cap,
        "impressions_removed_share": r_imp / imp,
        "nonclicks_removed_share": (r_imp - r_clk) / (imp - clk),
        "clicks_lost_share": r_clk / clk,
        "impressions_removed": int(r_imp),
        "clicks_lost": int(r_clk),
        "ctr_kept": kept_clk / kept_imp if kept_imp else np.nan,
        "ctr_removed": r_clk / r_imp if r_imp else np.nan,
        "ctr_all": clk / imp,
    }


def cohort_curves(df: pd.DataFrame, reach_levels: list[int]) -> pd.DataFrame:
    """Composition check: CTR by exposure number *within* users who reach at least N.

    df: one row per (total exposures of the user `n_total`, exposure number `k`) with
    `impressions` and `clicks`. For each N in reach_levels, keep users with n_total >= N
    and exposures k <= N, so every k on that curve is measured on the same set of users.
    If CTR still falls with k inside a fixed cohort, the decline is not just heavy users
    having lower CTR to begin with.
    """
    parts = []
    for n in reach_levels:
        sub = df[(df["n_total"] >= n) & (df["k"] <= n)]
        g = sub.groupby("k", as_index=False)[["impressions", "clicks"]].sum()
        if g.empty:  # nobody reaches N: no curve to report
            continue
        cur = frequency_curve(g)
        cur.insert(0, "reach_at_least", n)
        parts.append(cur)
    return pd.concat(parts, ignore_index=True)
