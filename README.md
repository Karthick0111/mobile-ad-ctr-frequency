# Mobile Ad Frequency and CTR: Avazu Click Logs

**[Read the write-up with charts →](https://karthick0111.github.io/mobile-ad-ctr-frequency/)**
(the same notebook is also viewable on GitHub at [`notebooks/mobile_ad_ctr_frequency.ipynb`](notebooks/mobile_ad_ctr_frequency.ipynb))

**Two-thirds of the apparent ad fatigue in 40.4 million mobile-ad impressions
is audience mix, not repetition. A frequency cap set from the pooled curve
would give up 2.7 times the clicks of one set from the same users' own
curve.**

- **Pooled view:** across all users, the 10th ad a user sees in a day has
  **47% lower click odds** than the 1st.
- **Same users:** among users who actually reach 10 ads that day, the drop is
  **16%** (95% CI 15–16%).
- **Composition share:** 66% of the pooled decline (64–68%) comes from *who*
  sees 10 ads a day. Heavy users have 37% lower click odds from their very
  first ad, before any repetition.
- **Pooled-curve cap: 3 a day.** Stop where click odds fall below 75% of the
  first exposure, and the pooled curve says cap at 3. That cuts **42% of
  impressions and 31% of clicks**.
- **Within-user cap: 15 a day.** The same users' curve never crosses that
  75% line, even at 50 ads a day. It flattens about 15% below the first
  exposure. A cap at 15, where that fatigue has run its course, cuts **17%
  of impressions and 11% of clicks**.

## The data

[Avazu's click-through-rate competition data](https://www.kaggle.com/c/avazu-ctr-prediction)
on Kaggle (`train.gz`):

- **Volume:** 40,428,967 mobile-ad impressions from 21–30 Oct 2014.
- **Fields:** an hourly timestamp, a click flag, and anonymised app, site,
  device and placement fields.
- **Kaggle copy:** the Hugging Face copies (`reczoo/Avazu_x1`, `x2`, `x4`)
  drop the date from `hour`, which breaks per-user ordering, so this project
  uses Kaggle's original.

**Read this before any CTR number.** Kaggle's data page says
non-clicks and clicks "are subsampled according to different strategies".
So the file's 17% CTR is not a real mobile CTR. Every comparison here uses
one of two measures that don't change under that sampling, as long as each
class was sampled at a constant rate:

- **Odds ratios.** When true CTR is small, an odds ratio approximates the
  true CTR ratio.
- **Shares of clicks and of non-clicks.** A cap's cost is the share of clicks
  it removes. Its reach is the share of non-click impressions it removes,
  which is close to its share of real impressions.

A test proves both properties on synthetic data (see Tests below).

## 1. What drives CTR: `outputs/ctr_drivers.csv`

Each segment is compared with all traffic. App and site categories are
compared with their own traffic type. A difference counts as **material**
only when all of these hold:

- the 95% interval excludes the benchmark;
- the odds differ by at least 10%;
- the segment carries at least 1% of impressions.

With 40M rows nearly everything is significant, so significance alone
filters nothing.

| Segment | Share of impressions | Click odds vs benchmark | Material |
|---|---|---|---|
| App traffic (vs all) | 36% | 0.66× | yes |
| Mobile-site traffic (vs all) | 64% | 1.21× | yes |
| Connection type 3 | 5% | 0.23× | yes |
| Connection type 2 | 8% | 0.76× | yes |
| Device type 0 | 5% | 1.31× | yes |
| Device type 4 | 2% | 0.52× | yes |
| Banner position 0 / 1 | 72% / 28% | 0.96× / 1.10× | no |
| App categories `f95efa07`, `07d7df22` (vs app) | 8%, 2% of app | 2.44×, 2.35× | yes |
| Site category `3e814130` (vs site) | 12% of site | 1.59× | yes |
| Any hour of the day (UTC) | 2–6% each | 0.93–1.12× | only 01:00 |
| Any weekday | 8–23% each | 0.91–1.10× | no |

- **Where the ad runs drives CTR.** In-app impressions have about half the
  click odds of mobile-web ones (0.54×).
- **When it runs barely matters.** Every hour of the day except one sits
  within ±10% of average.
- **Weekdays can't be separated from dates.** The window is 10 days, so each
  weekday appears only once or twice.
- **Codes are anonymised.** Category, device and connection codes are hashes
  in the source data and are shown as given.

## 2. Frequency: `outputs/freq_*.csv`

**Who counts as a user.**

- Avazu has no user ID. 82.5% of impressions share the placeholder
  `device_id` `a99f214a`.
- A user is the `device_id` when it's real. Otherwise it's `device_ip` +
  `device_model`, which gives 11.8M user keys.
- **The proxy's weakness:** it merges different people behind one IP who
  share a phone model, such as carrier NAT or office Wi-Fi. It also splits a
  person whose IP changes.

**How exposures are counted.**

- Each user's impressions are ordered by `hour` and numbered.
- The timestamp is hourly, so impressions within the same user-hour have no
  true order. They're tie-broken by `id`, an anonymised hash, which works as
  a random tie-break. That slightly flattens the curve; it never steepens it.
- The main analysis restarts the count each day, the unit most frequency caps
  use. A 10-day count gives the same answer.

**The composition check.** A pooled CTR-by-exposure curve compares first
exposures, seen by everyone, with 10th exposures, seen only by heavy users.
The check follows the *same* users: those reaching at least N ads that day
(N = 5, 10, 20, 50), from their 1st ad to their Nth.

| Click odds at the 10th ad vs the 1st | Daily count | 10-day count |
|---|---|---|
| All users (pooled) | 53.4% | 57.3% |
| Same users, reaching 10+ | 84.3% (83.6–85.0%) | 82.9% |
| Share of pooled decline that is composition | **66%** | 60% |

**Robustness checks.**

| Check | Why it matters | Result |
|---|---|---|
| Calendar | A user's 1st ad falls earlier in the window than their 10th, so a drift in CTR across days could pose as fatigue | Measuring each click against its own date-hour CTR leaves the within-user curve essentially unchanged |
| Identity | The IP + model proxy merges people | Users with a real `device_id` show *less* within-user fatigue: 3–7% at the 10th daily ad, against 14–17% for IP + model users. If anything, the proxy overstates fatigue |
| Left-censoring | Under the 10-day count, users seen before 21 Oct start mid-count | Restricting to users first seen after day 2 makes the pooled curve steeper, not flatter |

## 3. The frequency cap: `outputs/freq_caps_day.csv`, `outputs/freq_stops.csv`

**The rule:** stop serving once click odds are confidently below 75% of the
first exposure. "Confidently" means the upper 95% bound is below the line for
three exposures in a row.

| Daily cap | Set from | Impressions removed (non-click share) | Clicks lost |
|---|---|---|---|
| 3 | Pooled curve (crosses 75% at the 4th ad) | 41.8% | 30.7% |
| 15 | Within-user curve (never crosses 75%; flat after ~15) | 16.7% | 11.4% |

**Recommendation.**

- **Cap at about 15 a day, not 3.** Most of the lower CTR of heavy users'
  later impressions belongs to who the heavy users are, not to how often
  they've seen the ad.
- **Fix that with targeting or bid pricing, not a cap.** For example, bid by
  predicted CTR. A cap keeps heavy users' first few impressions, which are
  just as weak, and only removes the later ones.
- **15 is a guardrail, not an optimum.** The within-user curve has no sharp
  knee. A stricter 85% rule gives inconsistent answers across cohorts: the
  17th ad in one, the 42nd in another, never in a third.
- **"Clicks lost" is an upper bound.** It assumes no removed click would
  have happened on another impression.

## Limitations

- **Subsampling** is the main one. Avazu's sampling rates are undisclosed.
  - The odds ratios and click / non-click shares are exact only if each rate
    was constant.
  - Exposure numbers count *logged* impressions, so the cap numbers don't
    transfer to a live ad server. The method and the shape of the result do.
- **User proxy:** 82.5% of impressions rely on IP + device model, not a
  person.
- **Observational, not an experiment:** within-user decline could include
  growing tired of the app or site, not just the ad. A randomised frequency
  test, holding some users at lower caps, would settle the causal effect.
- **The data is old and anonymised:** one ad network, 10 days in 2014,
  hashed categories.

## Reproduce

The raw data is not in this repo, because Kaggle competition data is not
redistributable.

1. Accept the rules at https://www.kaggle.com/c/avazu-ctr-prediction/rules.
2. Download `train.gz` (1.1 GB) and put it in `data/raw/`.
3. Run the pipeline:

```bash
uv sync
uv run python src/prepare.py          # train.gz -> Parquet (about 10 s)
uv run python src/profile_drivers.py  # profile + CTR drivers
uv run python src/frequency.py        # exposure numbering, curves, caps, checks
uv run python src/headline.py         # headline numbers used above
uv run pytest                         # estimator tests on synthetic data
```

To rebuild the notebook page from the committed `outputs/` (no Kaggle data
needed), see [`notebooks/build_notebook.py`](notebooks/build_notebook.py).

**Stack:** Python 3.13, DuckDB (window functions over 40M rows), pandas,
SciPy, matplotlib, pytest, uv.

## Tests: `tests/test_estimators.py`

The estimators are tested on synthetic data where the right answer is known:

- **Wilson intervals:** about 95% coverage.
- **Materiality:** significant-but-small differences are not flagged.
- **Stopping point:** a planted decay curve gives the exact stopping point,
  on both the CTR and odds scales. A flat curve and a single noisy dip give
  none.
- **Cap impact:** matches hand-computed shares.
- **Composition check:**
  - A *pure* composition effect (heavy users click less, no fatigue) makes
    the pooled curve fall, while the within-cohort curve stays flat.
  - A real decline survives the within-cohort check.
- **Exposure numbering (DuckDB SQL):** placeholder fallback, ordering, the
  daily restart, and recovery of a planted decay end to end.
- **Subsampling:** keeping every click and 5% of non-clicks leaves the odds
  ratios and click / non-click shares unchanged.
