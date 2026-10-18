# News-state extension: delayed Isolation Forest news state for the v1 SVR

Question: Phase 1 (E8) found maritime-conflict news breaking out ~76 days before
the Bab el-Mandeb drop. Does a sustained news-anomaly state, aligned 30-90 days
back, (1) give an early warning and (2) improve the v1 SVR's R1 forecasts
through the 2024 crisis?

**Answer.**
1. **Early warning: yes, once.** The news alert fired on 2023-11-01 and stayed
   on for 136 days. R1's 7-day mean crossed 2 on 2023-12-27, 56 days later.
   Five other alerts were false alarms, and none lasted more than 14 days.
2. **Better forecasts: no.** Adding the state to the SVR does not improve the
   forecasts. The pre-specified version extrapolates to forecasts of R1 up to
   ~38. A bounded version is no better than the SVR without news and no better
   than a placebo with shifted timing. No SVR variant beats the trailing 7-day
   R1 average in any period, except a non-significant +1.7% in recovery.

An external fact-check reported a 36.6% crisis-period RMSE gain for this
design. That gain **does not reproduce** under a causal, monthly-refit
Isolation Forest. Its baseline numbers do reproduce: rolling SVR RMSE 1.051
here vs 1.047 there, and trailing 7-day 0.755 in both. So the difference lies
in how the news state is built, not in the SVR setup.

## Protocol

- **Target.** `target_r1_t7`, R1 seven days ahead, unchanged from v1.
- **Isolation Forest.** Fit on `news_maritime_conflict`,
  `news_yemen_abroad_conflict`, `news_conflict_score` and `news_tone_mean`.
  - 200 trees, refit at the start of each month on news rows from before that
    month (expanding window, first fit on 2019-06-29 to 2019-12-31).
  - Alert = anomaly score above the training 95th percentile.
  - Persistent alert = at least 3 alert days in the last 7.
- **State features.**
  - `if_pressure_mean_30_90`, `if_pressure_max_30_90`: anomaly excess, gated by
    persistence, over t-90 .. t-30 (`shift(30).rolling(61)`).
  - `if_alert_share_30_90`, `if_alert_share_recent14`.
  - `if_recovery_signal` = pressure × (1 - recent alert share).
- **SVR.** The v1 features (22) and saved hyperparameters (linear, C=1,
  eps=0.1), with no retuning. StandardScaler is fit on each training window.
- **Frozen.** One fit on origins up to 2022-12-24, so every label is known by
  2022-12-31.
- **Rolling.** Refit every 30 days from 2023-01-01. Training origins end 8
  days before each block, so every label is observed before the block starts
  (45 fits per version).
- **Training rows.** All versions train from 2020-04-06, the first date with a
  complete state window, so they see identical rows.
- **Evaluation.** Origins 2023-01-01 to 2026-09-06 (1,345). This is a
  walk-forward protocol, **not** comparable with the v1 static 2025-26 test
  table.
- **Controls.**
  - Rolling SVR + R1 history (`r1`, 7-day and 28-day means), with and without
    the state.
  - Placebo: the same state shifted circularly by a random 365+ days, 50 draws.
- **Uncertainty.** Paired circular 28-day block bootstrap, 2,000 resamples.

**Post-hoc variant (`_b`).** The pre-specified state is almost always 0 in
training windows before 2024, so standardizing it puts crisis values tens of
standard deviations out. The `_b` variant uses the same state in fixed [0, 1]
units: pressure is mapped as x → x/(1+x), shares are unchanged, and the
features enter the SVR unscaled. It was added because of this extrapolation
mechanism, not chosen on scores, and it is labelled post hoc throughout.

## Results

### RMSE by period

| Method | 2023 / onset | Jan-Jul 2024 | Aug 2024-Feb 2025 | Mar 2025-Sep 2026 | All |
|---|---:|---:|---:|---:|---:|
| Frozen SVR | 0.838 | 2.923 | 1.479 | 2.103 | 1.927 |
| Rolling SVR | 0.904 | 1.622 | 1.056 | 0.838 | 1.051 |
| Frozen SVR + news state | 0.909 | 3.197 | 1.418 | 1.993 | 1.949 |
| Rolling SVR + news state | 0.953 | 6.671 | 1.106 | 0.831 | 2.788 |
| Frozen SVR + bounded news state (post hoc) | 0.888 | 3.145 | 1.407 | 1.959 | 1.918 |
| Rolling SVR + bounded news state (post hoc) | 0.913 | 1.675 | 1.108 | 0.830 | 1.071 |
| Rolling SVR + R1 history | 0.991 | 1.362 | 0.873 | 0.772 | 0.962 |
| Rolling SVR + R1 history + bounded news state | 0.981 | 1.393 | 0.875 | 0.775 | 0.968 |
| Trailing 7-day R1 (baseline) | **0.614** | **0.792** | 0.890 | **0.768** | **0.755** |
| R1 today (baseline) | 0.707 | 1.025 | 1.176 | 1.005 | 0.968 |

In Jan-Jul 2024 the actual mean R1 was 4.71. Mean predictions in that period:

| Method | Mean prediction |
|---|---:|
| Frozen SVR | 2.02 |
| Rolling SVR | 3.88 |
| Rolling SVR + news state | 6.24 |
| Rolling SVR + bounded news state | 3.63 |
| Rolling SVR + R1 history + bounded news state | 3.93 |
| Trailing 7-day R1 | 4.69 |

### Does the news state add anything?

Each figure is the RMSE gain of rolling SVR + news state over rolling SVR, with
a 95% block-bootstrap CI. The placebo column gives the share of the 50 shifted
states that do at least as well.

| Period | Pre-specified | Bounded (post hoc) | Placebos at least as good (bounded) |
|---|---|---|---:|
| 2023 / onset | -5.4% [-8.1, +0.8] | -1.0% [-2.0, +1.5] | 64% |
| Jan-Jul 2024 | -311% [-401, -110] | -3.2% [-27.8, +14.7] | 72% |
| Aug 2024-Feb 2025 | -4.8% [-7.4, -2.4] | -5.0% [-7.5, -2.7] | 100% |
| Mar 2025-Sep 2026 | +0.9% [-1.2, +2.8] | +1.0% [-0.9, +2.7] | 0% |
| All | -165% [-272, -20] | -2.0% [-7.8, +4.8] | 84% |

Adding the bounded state on top of R1 history changes total RMSE by -0.6%
(CI -4.8 to +2.3). The news state adds no measurable forecast skill. The one
positive cell (post-crisis, +1%) is tiny, and its CI includes zero.

### Recognizing the crisis

The first origin from October 2023 at which a method's 7-day mean forecast
reaches R1 = 2 is compared with the date the actual targets reached it,
2023-12-20. Positive values mean late.

| Method | Days late |
|---|---:|
| R1 today | +7 |
| Rolling SVR + news state (pre-specified) | +9, by overshooting to 10-38 |
| Trailing 7-day R1 | +10 |
| Rolling SVR | +23 |
| Rolling SVR + bounded news state | +24 |
| Rolling SVR + R1 history + bounded news state | +24 |
| Frozen SVR | +77 |
| Frozen SVR + bounded news state | +119 |

No method forecasts the rise before R1 moves. A model frozen before 2023 has
never seen high news pressure next to high R1, so it cannot learn the link.
The rolling models learn it from the crisis itself, starting with the
January 2024 refit. By then, R1's own history carries the same information.

### Alert episodes, 2020-2026

| Start | End | Days | Outcome |
|---|---|---:|---|
| 2021-03-26 | 2021-04-05 | 11 | R1 already high (Ever Given) |
| 2022-05-09 | 2022-05-13 | 5 | false alarm |
| **2023-11-01** | **2024-03-15** | **136** | **true alert: R1 7-day mean > 2 after 56 days** |
| 2024-07-22 | 2024-07-26 | 5 | R1 already high (crisis) |
| 2024-10-04 | 2024-10-05 | 2 | R1 already high (crisis) |
| 2024-12-22 | 2025-01-02 | 12 | false alarm |
| 2025-03-18 | 2025-03-31 | 14 | false alarm |
| 2025-05-06 | 2025-05-11 | 6 | false alarm |
| 2025-07-08 | 2025-07-12 | 5 | false alarm |

The single true alert is about 10 times longer than any false alarm. Requiring
an alert to last 30+ days would separate it perfectly. That threshold would,
however, be fitted to one event.

## Interpretation

1. **Forecasting R1 a week ahead is a persistence problem.** In every period
   except recovery, a 7-day average of R1 beats every SVR. In recovery it is
   within noise of the R1-history SVR. Adding news does not change this.
2. **News does lead the crisis.** The persistent alert starts 7 weeks before
   shipping reacts and stays on through the crisis peak. This agrees with E8
   (76 days for the 2-sigma raw breakout). It is the result that supports the
   project's premise.
3. **That lead does not become forecast skill here.** With a single crisis,
   there is no earlier example from which a model could learn what high news
   pressure means for R1. The signal is usable as an event flag to read
   alongside the forecasts, not as a regression feature.
4. **The evidence is limited.** There is one event, the 30-90 day window was
   taken from E8 (which studied this same event), and there are 5 short false
   alarms. The finding is consistent with news as an early-warning signal; it
   does not establish it.

## Files

- `metrics.json`: protocol, period metrics, onset window (Dec 2023-Jan 2024),
  recognition dates, placebo summary, bootstrap CIs, versions.
- `period_metrics.csv`: MAE, RMSE, R², and mean prediction per method and period.
- `predictions.csv`: dated targets and all predictions.
- `alert_episodes.csv`, `news_state.csv`: alert episodes; daily alert,
  excess and state features, including the bounded variant.
- `placebo.csv`: per-draw shift and RMSE gain by period, both variants.
- `validation.json`: checks and the rolling fit log.
- `alert_timeline.png`: R1 7-day mean with alert episodes, and news pressure.
- `crisis_forecasts.png`: forecasts from Sep 2023 to Feb 2025, pre-specified vs bounded.
- `placebo_gain.png`: placebo gain distribution vs the real bounded state.

## Verification

- Daily dates are contiguous, and `target_r1_t7` equals `r1` shifted by 7 days.
- **No future data.** Rebuilding the news state from news truncated at
  2023-11-15 reproduces the full-data state exactly up to that date.
- Every rolling fit asserts that its last training label falls before its
  block starts.
- The Isolation Forest scores each month using only earlier months.
- All figures were inspected visually.

Reproduce from the repository root (~4 minutes):

```bash
.venv/bin/python 'Phase 2/src/news_state_svr.py'
```
