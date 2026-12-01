"""Write notebooks/mobile_ad_ctr_frequency.ipynb from the cells below.

The notebook reads only the committed CSVs in outputs/, so it runs without the
Kaggle data. Build, execute and publish:

    uv run python notebooks/build_notebook.py
    uv run jupyter nbconvert --to notebook --execute --inplace notebooks/mobile_ad_ctr_frequency.ipynb
    uv run jupyter nbconvert --to html --no-input notebooks/mobile_ad_ctr_frequency.ipynb --output-dir docs --output index
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Mobile ad frequency and CTR: Avazu click logs

**Two-thirds of the apparent ad fatigue is audience mix, not repetition.**

- **Pooled view:** across all users, the 10th ad a user sees in a day has 47% lower click
  odds than the 1st.
- **Same users:** among users who actually reach 10 ads that day, the drop is 16%.
- **Why the views differ:** the gap is who sees 10 ads a day. Heavy users click less from
  their very first ad.
- **Cost of reading the pooled curve:** a daily frequency cap set from it (3 a day) would
  give up **31% of clicks**. Set from the within-user curve (15 a day), the cap gives up
  **11%**, 2.7 times fewer.

Data: Avazu's public mobile-ad click log from the Kaggle competition
[`avazu-ctr-prediction`](https://www.kaggle.com/c/avazu-ctr-prediction). That is
40,428,967 impressions over 10 days (21–30 Oct 2014), with an hourly timestamp, a click
flag, and anonymised app, site and device fields.

Code and method: [github.com/Karthick0111/mobile-ad-ctr-frequency](https://github.com/Karthick0111/mobile-ad-ctr-frequency)."""),
    code("""import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter

OUT = "../outputs/"
SURFACE, INK, INK2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#a9a8a2"
BLUE, ORANGE = "#2a78d6", "#eb6834"          # categorical slots 1 and 2 (validated pair)
BLUES = ["#86b6ef", "#5598e7", "#2a78d6", "#184f95"]  # one-hue ramp for an ordered variable
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 110,
})
H = pd.read_csv(OUT + "headline.csv", index_col=0)["value"]
prof = pd.read_csv(OUT + "profile.csv", index_col=0)["value"]"""),
    md("""## The data, and one thing to know before reading any CTR

Avazu subsampled the log: Kaggle's data page says non-clicks and clicks were subsampled
"according to different strategies". So the 17% CTR below is not a real mobile CTR.
Real mobile CTRs are typically well under 1%.

Two measures don't change under that sampling, as long as each class was sampled at a
constant rate. Every comparison in this notebook uses one of them:

- **Relative CTR as an odds ratio.** When true CTR is small, it approximates the true
  CTR ratio. "0.84" means a click is 16% less likely.
- **Share of clicks, and share of non-clicks.** A frequency cap's cost is the share of
  clicks it removes. Its reach is the share of non-click impressions it removes, which is
  close to its share of real impressions."""),
    code("""pd.DataFrame({"value": [
    f"{int(prof.impressions):,}", f"{prof.first_hour[:10]} to {prof.last_hour[:10]}",
    f"{float(prof.ctr):.2%} (subsampled, not a real CTR)",
    f"{float(prof.app_traffic_share):.1%}",
    f"{float(prof.placeholder_device_id_share):.1%}",
    f"{int(prof.distinct_device_ids):,}", f"{int(prof.distinct_user_keys):,}",
]}, index=["Impressions", "Dates", "CTR in the file", "In-app share (rest is mobile web)",
           "device_id = placeholder a99f214a", "Distinct real device_ids", "Users (proxy, see section 2)"])"""),
    md("""## 1. What drives CTR: where the ad runs, not when

Each segment's click odds are compared with all traffic. App and site categories are
compared with their own traffic type, so an app category is measured against all app
traffic.

With 40 million rows almost every difference is statistically significant, so
significance is not the filter. A segment counts as **material** when all of these hold:

- its 95% interval excludes the benchmark;
- its odds differ from the benchmark by at least 10%;
- it carries at least 1% of impressions.

Category, device and connection values are anonymised hashes or codes in the source data,
so they're shown as given."""),
    code("""d = pd.read_csv(OUT + "ctr_drivers.csv")
show = {
    "traffic_type": ["App", "Mobile site"],
    "device_conn_type": ["0", "2", "3"],
    "device_type": ["1", "0", "4"],
    "banner_pos": ["0", "1"],
    "app_category": ["0f2161f8", "cef3e649", "8ded1f7a", "f95efa07", "07d7df22"],
    "site_category": ["f028772b", "28905ebd", "3e814130", "50e219e0"],
}
names = {"traffic_type": "Traffic", "device_conn_type": "Connection type", "device_type": "Device type",
         "banner_pos": "Banner position", "app_category": "App category (vs app)",
         "site_category": "Site category (vs site)"}
rows = pd.concat([d[(d.dimension == k) & d.level.astype(str).isin(v)].assign(
    order=lambda x, v=v: x.level.astype(str).map({s: i for i, s in enumerate(v)})).sort_values("order")
    for k, v in show.items()])
rows["label"] = rows.apply(lambda r: f"{names[r.dimension]}: {r.level}  ({r.share_of_impressions:.0%})", axis=1)

fig, ax = plt.subplots(figsize=(9, 7.4))
y = range(len(rows))
for yi, (_, r) in zip(y, rows.iterrows()):
    c = BLUE if r.material else MUTED
    ax.hlines(yi, r.odds_ratio_lo, r.odds_ratio_hi, color=c, linewidth=2)
    ax.plot(r.odds_ratio, yi, "o", color=c, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
ax.axvspan(1 / 1.1, 1.1, color=GRID, alpha=0.6, linewidth=0)
ax.axvline(1, color=INK2, linewidth=1)
ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 0.75, 1, 1.5, 2, 3])
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
ax.minorticks_off()
ax.set_yticks(list(y), rows.label)
ax.invert_yaxis()
ax.set_xlabel("Click odds vs benchmark (log scale; share of impressions in brackets)")
ax.set_title("Placement and connection move CTR; banner position barely does")
ax.set_ylim(len(rows) - 0.5, -1.6)
ax.annotate("Within ±10%: not material", (1, -1.0), ha="center", va="center", color=INK2, fontsize=10,
            bbox=dict(boxstyle="square,pad=0.2", facecolor=SURFACE, edgecolor="none"))
ax.annotate("Blue = material   Grey = not material", (0.01, -0.09), xycoords="axes fraction",
            color=INK2, fontsize=10, va="top")
ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()"""),
    code("""app, site = d[d.dimension == "traffic_type"].set_index("level").loc[["App", "Mobile site"], "ctr"]
odds = lambda p: p / (1 - p)
print(f"App vs mobile site: click odds {odds(app) / odds(site):.2f}x")
t = rows[["dimension", "level", "impressions", "share_of_impressions", "ctr", "odds_ratio",
          "odds_ratio_lo", "odds_ratio_hi", "material"]].copy()
t["share_of_impressions"] = t.share_of_impressions.map("{:.1%}".format)
t["ctr"] = t.ctr.map("{:.1%}".format)
for c in ["odds_ratio", "odds_ratio_lo", "odds_ratio_hi"]:
    t[c] = t[c].round(2)
t.rename(columns={"ctr": "ctr (subsampled)"}).reset_index(drop=True)"""),
    md("""- **App vs mobile site is the largest material split.** In-app impressions have about
  half the click odds of mobile-web ones.
- **Connection type 3 is the most extreme segment.** It carries 5% of traffic at under a
  quarter of the average odds.
- **Category matters within each traffic type.** Two app categories (8% and 2% of app
  traffic) have about 2.4 times the odds of app traffic overall.
- **Banner position 0 vs 1 is not material.** It is significant, but each position sits
  within 10% of average.

**Time doesn't drive it either.** Every hour of the day (UTC) sits within 10% of average,
except 01:00, which is 12% above.

Weekdays are also within 10%. That comparison is weak in any case: the window covers
10 days, so each weekday appears only once or twice and is confounded with its date."""),
    code("""h = d[d.dimension == "hour_of_day_utc"].copy()
h["hr"] = h.level.astype(int); h = h.sort_values("hr")
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.axhspan(1 / 1.1, 1.1, color=GRID, alpha=0.6, linewidth=0)
ax.fill_between(h.hr, h.odds_ratio_lo, h.odds_ratio_hi, color=BLUE, alpha=0.2, linewidth=0)
ax.plot(h.hr, h.odds_ratio, color=BLUE, linewidth=2)
ax.axhline(1, color=INK2, linewidth=1)
ax.set_ylim(0.8, 1.2); ax.set_xlim(0, 23); ax.set_xticks(range(0, 24, 3))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
ax.set_xlabel("Hour of day (UTC)"); ax.set_ylabel("Click odds vs all hours")
ax.annotate("±10% band", (23, 1.1), xytext=(-4, 4), textcoords="offset points", ha="right", color=INK2, fontsize=10)
ax.set_title("Hour of day stays inside the ±10% band")
plt.tight_layout(); plt.show()"""),
    md("""## 2. Frequency: does CTR fall with each extra ad a user sees?

**Who counts as a user.**

- Avazu has no user ID. 82.5% of impressions carry the same placeholder `device_id`
  (`a99f214a`).
- A user here is the `device_id` where it's real. Otherwise it's `device_ip` + `device_model`.
- **The proxy's weakness:** it merges different people behind one IP who share a phone
  model, such as carrier NAT or office Wi-Fi. It also splits a person whose IP changes.
  So some "heavy users" are really shared IPs.

**How exposures are counted.**

- Each user's impressions are ordered by `hour` and numbered: 1st, 2nd, 3rd ad.
- The timestamp is hourly, so impressions within the same user-hour have no true order.
  They're ordered by `id`, an anonymised hash, which works as a random tie-break. That
  slightly flattens the curve; it never steepens it.
- The count restarts each day, the unit most frequency caps use. The 10-day count gives
  the same picture (below).

**The trap is composition.** The pooled curve compares 1st exposures, seen by everyone,
with 10th exposures, seen only by heavy users. If heavy users simply click less, the
curve falls with no fatigue at all.

**The check:** take only the users who reach at least N ads that day, and follow those
same users from their 1st ad to their Nth."""),
    code("""p = pd.read_csv(OUT + "freq_curve_day.csv").query("k <= 50")
coh = pd.read_csv(OUT + "freq_cohorts_day.csv")
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.fill_between(p.k, p.or_to_first_lo, p.or_to_first_hi, color=ORANGE, alpha=0.2, linewidth=0)
ax.plot(p.k, p.or_to_first, color=ORANGE, linewidth=2, label="All users (pooled)")
for n, colour in zip([5, 10, 20, 50], BLUES):
    c = coh[coh.reach_at_least == n]
    ax.fill_between(c.k, c.or_to_first_lo, c.or_to_first_hi, color=colour, alpha=0.15, linewidth=0)
    ax.plot(c.k, c.or_to_first, color=colour, linewidth=2, label=f"Same users, reaching {n}+ that day")
ax.annotate("Same users\\n(4 cohorts)", (50, 0.86), xytext=(4, 0), textcoords="offset points",
            va="center", color=INK2, fontsize=10)
ax.annotate("All users (pooled)", (50, p.or_to_first.iloc[-1]), xytext=(-4, -14), textcoords="offset points",
            ha="right", color=INK2, fontsize=10)
ax.axhline(0.75, color=INK2, linewidth=1, linestyle="--")
ax.annotate("75% of first-exposure odds", (50, 0.75), xytext=(-4, -4), textcoords="offset points",
            ha="right", va="top", color=INK2, fontsize=10)
ax.set_ylim(0.4, 1.05); ax.set_xlim(1, 58)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set_xlabel("Exposure number that day (1st ad, 2nd ad, ...)")
ax.set_ylabel("Click odds vs 1st exposure")
ax.set_title("Within the same users, CTR falls far less than the pooled curve says")
ax.legend(loc="center right", bbox_to_anchor=(1, 0.36), fontsize=10)
plt.tight_layout(); plt.show()"""),
    code("""pd.DataFrame({
    "Click odds at 10th ad vs 1st": [f"{H.pooled_or_at_k10:.1%}",
        f"{H.within_user_or_at_k10:.1%}  [{H.within_user_or_at_k10_lo:.1%}, {H.within_user_or_at_k10_hi:.1%}]"],
}, index=["All users (pooled)", "Same users, reaching 10+ that day"]).assign(
    **{"Decline": lambda x: [f"{1 - H.pooled_or_at_k10:.0%}", f"{1 - H.within_user_or_at_k10:.0%}"]})"""),
    md("""**How much of the pooled decline is composition:** about **66%**, with a range of
64–68% from the interval ends. That's the share of the pooled decline at the 10th ad that
disappears when the same users are followed.

**What the real fatigue looks like:**

- It is steepest early: odds are 7–11% below the first exposure by the 5th ad.
- It flattens 14–17% below the first exposure by the 10th to 15th ad.
- It barely moves after that. Users who reach 50 a day are still at 82% of their own
  first-exposure odds on their 50th.

**Heavy users start lower.** Users who see 10+ ads in a day have 37% lower click odds on
their *first* ad of the day than the average first exposure. That gap exists before any
repetition, and it's the composition effect.

**Robustness checks.**

| Check | Why it matters | Result |
|---|---|---|
| Calendar | A user's 1st ad falls earlier in the window than their 10th, so a drift in CTR across days could pose as fatigue | Measuring each click against the CTR of its own date-hour leaves the within-user curve essentially unchanged |
| Identity | The IP + model proxy merges people | Users with a real `device_id` show *less* fatigue: 3–7% at their 10th ad of the day, against 14–17% for IP + model users. They only reach 14–23% by the 20th–50th ad. If anything, the proxy overstates fatigue, so the composition conclusion holds |
| 10-day window instead of daily | Tests that the daily restart isn't driving the result | Pooled 43% decline at the 10th exposure vs 17% within users: composition is 60% |
| Left-censoring (10-day count only; the daily count restarts at midnight) | Users seen before 21 Oct start mid-count | Restricting to users first seen after day 2 makes the pooled curve steeper, not flatter, so censoring doesn't create the decline |"""),
    code("""chk = pd.read_csv(OUT + "freq_cohorts_checks.csv").query("window == 'day' and reach_at_least == 20")
adj = chk[chk.check == "date-hour adjusted"].set_index("k")
dev = chk[chk.check == "key: device_id"].set_index("k")
ipm = chk[chk.check == "key: ip_plus_model"].set_index("k")
pd.DataFrame({
    "CTR ratio": adj.ctr_rel_to_first, "Date-hour adjusted": adj.oe_rel_to_first,
    "Odds: real device_id users": dev.or_to_first, "Odds: ip + model users": ipm.or_to_first,
}).loc[[1, 2, 5, 10, 15, 20]].round(3).rename_axis("Exposure (users reaching 20+ that day)")"""),
    md("""## 3. The frequency cap: what each curve would recommend

**The rule:** stop serving once a user's click odds are confidently below 75% of their
first exposure. "Confidently" means the upper 95% bound is below that line for three
exposures in a row.

**Applied to the two curves:**

- **Pooled curve:** it crosses at the 4th ad, so the cap is **3 a day**.
- **Within-user curves:** none of them crosses, all the way to 50 ads a day.
- A stricter 85% line gives inconsistent answers across cohorts. It's crossed at the
  17th ad in one, the 42nd in another, and never in a third.

**Why no exact optimum:** the within-user curve is flat beyond about 15. So there's no
sharp point where an extra ad stops paying. A cap of **15 a day** is a guardrail where
fatigue has run its course, not an optimum.

Each point below is one cap, from 2 to 50 a day:
- **Horizontal axis:** the share of non-click impressions the cap removes (its reach).
- **Vertical axis:** the share of clicks it gives up (its cost).

Points below the diagonal remove impressions with below-average CTR."""),
    code("""caps = pd.read_csv(OUT + "freq_caps_day.csv").query("2 <= cap <= 50")
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot([0, 0.55], [0, 0.55], color=GRID, linewidth=1.5)
ax.annotate("clicks lost = impressions removed", (0.36, 0.36), xytext=(-6, 6), textcoords="offset points",
            ha="right", rotation=0, color=INK2, fontsize=10)
ax.plot(caps.nonclicks_removed_share, caps.clicks_lost_share, "-", color=BLUE, linewidth=2)
for cap, colour, label, dx in [(int(H.pooled_cap), ORANGE, "Pooled-curve cap", -10), (int(H.within_cap), BLUE, "Within-user cap", 10)]:
    r = caps.set_index("cap").loc[cap]
    ax.plot(r.nonclicks_removed_share, r.clicks_lost_share, "o", color=colour, markersize=10,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
    ax.annotate(f"{label}: {cap} a day\\n{r.nonclicks_removed_share:.0%} of impressions, {r.clicks_lost_share:.0%} of clicks",
                (r.nonclicks_removed_share, r.clicks_lost_share), xytext=(dx, 0), textcoords="offset points",
                ha="right" if dx < 0 else "left", va="center", color=INK, fontsize=10)
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set_xlim(0, 0.55); ax.set_ylim(0, 0.45)
ax.set_xlabel("Impressions removed by the cap (share of non-clicks)")
ax.set_ylabel("Clicks lost")
ax.set_title("A pooled-curve cap gives up 2.7× the clicks")
plt.tight_layout(); plt.show()"""),
    code("""t = pd.read_csv(OUT + "freq_caps_day.csv").set_index("cap").loc[[2, 3, 4, 5, 8, 10, 15, 20, 30, 50]]
pd.DataFrame({
    "Impressions removed (non-click share)": t.nonclicks_removed_share.map("{:.1%}".format),
    "Clicks lost": t.clicks_lost_share.map("{:.1%}".format),
    "CTR kept vs removed (subsampled)": [f"{a:.1%} vs {b:.1%}" for a, b in zip(t.ctr_kept, t.ctr_removed)],
}).rename_axis("Daily cap")"""),
    md("""**Recommendation.**

- **Set the cap from the within-user curve, at about 15 a day.** That removes 17% of
  impressions for 11% of clicks.
- **Don't use the pooled cap of 3 a day.** It would remove 42% of impressions and 31% of
  clicks. Most of the lower CTR it is reacting to belongs to *who* the heavy users are,
  not to how often they've seen the ad.
- **Use a different lever for heavy users.** Their low CTR is a targeting or bid-pricing
  problem, such as bidding by predicted CTR. A frequency cap is the wrong tool: it removes
  their later impressions but keeps their first few, which are just as weak.

**What a cap's "clicks lost" means here:** an upper bound. It assumes none of the removed
clicks would have happened on another impression.

## Limitations

- **Subsampling:** this is the largest caveat. Avazu sampled clicks and non-clicks at
  different, undisclosed rates.
  - The odds ratios and click / non-click shares are exact only if each rate was constant.
  - Exposure numbers count *logged* impressions, not every impression served. A cap of
    15 logged impressions is more than 15 real ones, so the cap numbers don't transfer to
    a live ad server. The method and the shape of the result do.
- **User proxy:** 82.5% of impressions rely on IP + device model, which is not a person.
- **Observational, not an experiment:** within-user decline could still include users
  growing tired of the app or site itself, not just the ad. A randomised frequency test,
  holding some users at lower caps, is what would settle the causal effect.
- **The data is old and anonymised:** one ad network, 10 days in 2014, with hashed
  categories."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    # nbconvert uses this as the HTML <title> (browser tab and link previews).
    "title": "Mobile Ad Frequency and CTR: Avazu Click Logs",
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
})
nbf.write(nb, HERE / "mobile_ad_ctr_frequency.ipynb")
print("wrote", HERE / "mobile_ad_ctr_frequency.ipynb")
