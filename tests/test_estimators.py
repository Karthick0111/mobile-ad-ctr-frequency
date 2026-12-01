"""Estimator tests on synthetic data where the right answer is known."""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from estimators import (  # noqa: E402
    cap_impact,
    cohort_curves,
    ctr_table,
    frequency_curve,
    stopping_point,
    wilson_ci,
)
from exposures import cohort_cells_sql, curve_by_k_sql, numbered_sql  # noqa: E402

RNG = np.random.default_rng(7)


# ---------- Wilson interval ----------

def test_wilson_known_edges():
    lo, hi = wilson_ci(0, 10)
    assert lo == pytest.approx(0, abs=1e-12) and 0.25 < hi < 0.32
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def test_wilson_coverage_is_about_95_percent():
    p, n, reps = 0.17, 400, 4000
    clicks = RNG.binomial(n, p, size=reps)
    lo, hi = wilson_ci(clicks, np.full(reps, n))
    coverage = np.mean((lo <= p) & (p <= hi))
    assert 0.93 < coverage < 0.97


# ---------- materiality ----------

def test_ctr_table_flags_material_not_merely_significant():
    overall = 0.17
    n = 2_000_000
    seg = pd.DataFrame({
        "segment": ["double", "tiny_shift", "same"],
        "impressions": [n, n, n],
        "clicks": [int(n * 0.34), int(n * 0.175), int(n * 0.17)],
    })
    t = ctr_table(seg, overall).set_index("segment")
    assert t.loc["double", "material"]
    # +2.9% relative: significant at n = 2M, but below the 10% materiality bar
    assert t.loc["tiny_shift", "significant"] and not t.loc["tiny_shift", "material"]
    assert not t.loc["same", "significant"]


# ---------- frequency curve and stopping point ----------

def planted_decay(n_per_k=500_000, k_max=30, p1=0.20, decay=0.9):
    k = np.arange(1, k_max + 1)
    p = p1 * decay ** (k - 1)
    return pd.DataFrame({"k": k, "impressions": n_per_k, "clicks": RNG.binomial(n_per_k, p)})


def test_stopping_point_recovers_planted_half_life():
    # 0.9^(k-1) < 0.5 first at k = 8 (0.9^7 = 0.478); k = 7 sits at 0.531.
    cur = frequency_curve(planted_decay())
    assert stopping_point(cur, threshold=0.5, scale="ctr") == 8


def test_stopping_point_on_odds_scale():
    # Odds at k: 0.2*0.9^(k-1) / (1 - 0.2*0.9^(k-1)); vs k=1 odds of 0.25.
    # Odds ratio vs k=1: k=6 -> 0.536, k=7 -> 0.476, so the first k below 0.5 is 7
    # (one earlier than on the CTR scale, where k=7 is still 0.531).
    cur = frequency_curve(planted_decay(n_per_k=5_000_000))
    assert stopping_point(cur, threshold=0.5, scale="odds") == 7
    # Odds ratio falls faster than the CTR ratio, so it never stops later.
    assert stopping_point(cur, 0.6, scale="odds") <= stopping_point(cur, 0.6, scale="ctr")


def test_stopping_point_none_when_flat():
    cur = frequency_curve(planted_decay(decay=1.0))
    assert stopping_point(cur, threshold=0.5) is None


def test_stopping_point_ignores_single_noisy_dip():
    cur = frequency_curve(planted_decay(decay=1.0))
    cur.loc[cur.k == 5, ["ctr", "ctr_hi"]] = 0.01  # one bad point
    assert stopping_point(cur, threshold=0.5, sustained=3) is None


# ---------- cap impact ----------

def test_cap_impact_hand_computed():
    cur = pd.DataFrame({"k": [1, 2, 3, 4], "impressions": [100, 80, 50, 20], "clicks": [20, 12, 5, 1]})
    r = cap_impact(cur, cap=2)
    assert r["impressions_removed"] == 70 and r["clicks_lost"] == 6
    assert r["impressions_removed_share"] == pytest.approx(70 / 250)
    assert r["clicks_lost_share"] == pytest.approx(6 / 38)
    assert r["ctr_kept"] == pytest.approx(32 / 180)
    assert r["ctr_removed"] == pytest.approx(6 / 70)
    assert r["nonclicks_removed_share"] == pytest.approx(64 / 212)


def test_odds_ratio_and_shares_survive_constant_rate_subsampling():
    """Keep every click and 5% of non-clicks: odds ratios and the click / non-click
    shares removed by a cap are unchanged; the plain CTR ratio is not."""
    true = pd.DataFrame({"k": [1, 2, 3], "impressions": [1_000_000, 600_000, 300_000],
                         "clicks": [10_000, 4_000, 1_200]})
    samp = true.copy()
    samp["impressions"] = samp["clicks"] + (true["impressions"] - true["clicks"]) * 0.05
    t, s_ = frequency_curve(true), frequency_curve(samp)
    assert s_["or_to_first"].to_numpy() == pytest.approx(t["or_to_first"].to_numpy())
    assert not s_["rel_to_first"].to_numpy() == pytest.approx(t["rel_to_first"].to_numpy(), rel=0.02)
    a, b = cap_impact(true, 1), cap_impact(samp, 1)
    assert a["clicks_lost_share"] == pytest.approx(b["clicks_lost_share"])
    assert a["nonclicks_removed_share"] == pytest.approx(b["nonclicks_removed_share"])
    # in the true data (1% CTR) the non-click share is close to the impression share
    assert a["nonclicks_removed_share"] == pytest.approx(a["impressions_removed_share"], abs=0.005)


# ---------- composition check ----------

def simulate_users(n_users, decay, heavy_users_click_less):
    """Users with Poisson-ish exposure counts. If heavy_users_click_less, a user's
    base CTR falls with their total exposures (pure composition); `decay` is the true
    within-user decline per exposure."""
    n_total = RNG.geometric(0.15, size=n_users)
    base = np.where(heavy_users_click_less, 0.30 / np.sqrt(n_total), 0.20)
    rows = []
    for n, b in zip(n_total, base):
        k = np.arange(1, n + 1)
        rows.append(pd.DataFrame({"n_total": n, "k": k, "click": RNG.random(n) < b * decay ** (k - 1)}))
    df = pd.concat(rows, ignore_index=True)
    return df.groupby(["n_total", "k"], as_index=False).agg(impressions=("click", "size"), clicks=("click", "sum"))


def test_cohort_curves_expose_pure_composition_effect():
    cells = simulate_users(60_000, decay=1.0, heavy_users_click_less=True)
    pooled = frequency_curve(cells.groupby("k", as_index=False)[["impressions", "clicks"]].sum())
    # Pooled curve falls even though no user's CTR changes with exposure ...
    assert pooled.set_index("k").loc[8, "rel_to_first"] < 0.75
    # ... but within users reaching 8+, CTR at exposure 8 matches exposure 1.
    c8 = cohort_curves(cells, [8])
    assert c8.set_index("k").loc[8, "rel_to_first"] == pytest.approx(1.0, abs=0.12)


def test_cohort_curves_keep_a_real_decline():
    cells = simulate_users(60_000, decay=0.9, heavy_users_click_less=False)
    c8 = cohort_curves(cells, [8]).set_index("k")
    assert c8.loc[8, "rel_to_first"] == pytest.approx(0.9**7, abs=0.08)


# ---------- SQL exposure numbering ----------

def tiny_log():
    ts = pd.Timestamp("2014-10-21 00:00")
    return pd.DataFrame({
        "id":           ["b", "a", "c", "d", "e", "f"],
        "click":        [1, 0, 0, 1, 0, 0],
        "hour":         [ts, ts, ts + pd.Timedelta(hours=1), ts, ts + pd.Timedelta(days=1), ts],
        "device_id":    ["u1", "u1", "u1", "a99f214a", "a99f214a", "a99f214a"],
        "device_ip":    ["ip9", "ip9", "ip9", "ip1", "ip1", "ip2"],
        "device_model": ["m", "m", "m", "m1", "m1", "m1"],
    })


def test_numbering_orders_by_hour_then_id_and_uses_proxy():
    log = tiny_log()
    con = duckdb.connect()
    con.register("log", log)
    got = con.sql(numbered_sql("log")).df().set_index("id")
    # u1: a (00h) then b (00h, tie broken by id) then c (01h)
    assert got.loc[["a", "b", "c"], "k"].tolist() == [1, 2, 3]
    assert got.loc["a", "user_key"] == "d:u1"
    # placeholder device_id falls back to ip + model: d and e share a user, f does not
    assert got.loc["d", "user_key"] == got.loc["e", "user_key"] == "ipm:ip1|m1"
    assert got.loc[["d", "e", "f"], "k"].tolist() == [1, 2, 1]
    assert got.loc["d", "n_total"] == 2 and got.loc["f", "n_total"] == 1


def test_daily_window_restarts_count():
    con = duckdb.connect()
    con.register("log", tiny_log())
    got = con.sql(numbered_sql("log", window="day")).df().set_index("id")
    assert got.loc["e", "k"] == 1  # next day, so count restarts


def test_sql_pipeline_recovers_planted_decay_end_to_end():
    n_users, k_max, p1, decay = 40_000, 12, 0.25, 0.85
    n_total = RNG.integers(1, k_max + 1, size=n_users)
    uid = np.repeat(np.arange(n_users), n_total)
    k = np.concatenate([np.arange(1, n + 1) for n in n_total])
    log = pd.DataFrame({
        "id": [f"{i:09d}" for i in range(len(uid))],
        "click": (RNG.random(len(uid)) < p1 * decay ** (k - 1)).astype(int),
        "hour": pd.Timestamp("2014-10-21") + pd.to_timedelta(k, unit="h"),
        "device_id": [f"dev{u}" for u in uid],
        "device_ip": "x", "device_model": "y",
    })
    con = duckdb.connect()
    con.register("log", log)
    cur = frequency_curve(con.sql(curve_by_k_sql("log")).df())
    assert cur["impressions"].sum() == len(log)
    assert cur.set_index("k").loc[6, "rel_to_first"] == pytest.approx(decay**5, abs=0.06)
    cells = con.sql(cohort_cells_sql("log", max_k=10)).df()
    assert cells["n_total"].max() == 11  # capped at max_k + 1
    c10 = cohort_curves(cells, [10]).set_index("k")
    assert c10.loc[10, "rel_to_first"] == pytest.approx(decay**9, abs=0.08)
