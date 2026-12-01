"""User key and exposure numbering, in DuckDB SQL.

User proxy: `device_id` when it is not Avazu's placeholder value `a99f214a`, otherwise
`device_ip` + `device_model`. The fallback merges different people behind one IP
(carrier NAT, office Wi-Fi) who share a phone model, and splits one person whose IP
changes. So "heavy users" under the fallback are partly shared IPs; the composition
check (estimators.cohort_curves) exists because of this.

Ordering: `hour` is the only timestamp, so impressions within the same user-hour have
no true order. They are ordered by `id`, an anonymised hash, which is effectively a
random tie-break. A random tie-break smears within-hour clicks evenly across the tied
exposure numbers, which flattens the curve slightly rather than steepening it.
"""

PLACEHOLDER_DEVICE_ID = "a99f214a"

USER_KEY_SQL = f"""
CASE WHEN device_id <> '{PLACEHOLDER_DEVICE_ID}' THEN 'd:' || device_id
     ELSE 'ipm:' || device_ip || '|' || device_model END
"""


def numbered_sql(source: str, window: str = "all") -> str:
    """SELECT that adds user_key, exposure number k and the user's total n_total.

    window="all" numbers exposures across the whole 10 days; window="day" restarts
    the count each calendar day (the unit most daily frequency caps use).
    `source` must expose columns id, click, hour (TIMESTAMP), device_id, device_ip,
    device_model.
    """
    part = "user_key" if window == "all" else "user_key, CAST(hour AS DATE)"
    return f"""
    WITH u AS (SELECT *, {USER_KEY_SQL} AS user_key FROM {source})
    SELECT *,
           row_number() OVER (PARTITION BY {part} ORDER BY hour, id) AS k,
           count(*)     OVER (PARTITION BY {part})                   AS n_total
    FROM u
    """


def curve_from_numbered(numbered: str, where: str = "TRUE") -> str:
    """Impressions and clicks by exposure number k (all k, no truncation), from a
    relation that already has k (the output of numbered_sql)."""
    return f"""
    SELECT k, count(*) AS impressions, sum(click) AS clicks
    FROM {numbered} WHERE {where}
    GROUP BY k ORDER BY k
    """


def cohort_cells_from_numbered(numbered: str, max_k: int = 100, where: str = "TRUE") -> str:
    """Impressions and clicks by (n_total, k) for k <= max_k. n_total is capped at
    max_k + 1, which keeps every cohort "users reaching at least N" for N <= max_k exact."""
    return f"""
    SELECT least(n_total, {max_k + 1}) AS n_total, k,
           count(*) AS impressions, sum(click) AS clicks
    FROM {numbered}
    WHERE k <= {max_k} AND {where}
    GROUP BY 1, 2 ORDER BY 1, 2
    """


def curve_by_k_sql(source: str, window: str = "all") -> str:
    return curve_from_numbered(f"({numbered_sql(source, window)})")


def cohort_cells_sql(source: str, window: str = "all", max_k: int = 100) -> str:
    return cohort_cells_from_numbered(f"({numbered_sql(source, window)})", max_k)
