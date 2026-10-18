# Year-pair check: train on one year, validate on the next

Question: do the v1 models forecast well in calm years, so that their failure
can be blamed on the 2024 Red Sea crisis alone?

**Answer: no.** The models do not forecast well in calm years either. Outside
the crisis, R1 seven days ahead is mostly day-to-day noise. No model and no
baseline does much better than guessing that year's average. 2024 is the
*easiest* year to forecast with simple rules. The models fail there because
they have never seen crisis-level inputs and are not given R1's own history.

## When is the crisis spike?

| Milestone | Date | R1 |
|---|---|---|
| Pre-crisis level (to Nov 2023) | — | mean 0.48, sd 0.61 |
| Galaxy Leader hijacking | 2023-11-19 | no visible move |
| Maersk pauses Bab el-Mandeb | 2023-12-15 | daily R1 jumps the next day |
| 7-day mean first above 2 | 2023-12-27 | |
| 7-day mean first above 3 | 2024-01-01 | |
| 28-day mean peak | 2024-02-21 | 5.40 |
| Daily peak | 2024-03-01 | 6.89 |
| 7-day mean last above 3 | 2024-10-05 | |

R1 decays through late 2024. Traffic does not recover: Bab el-Mandeb averages
74 ships/day in 2023 and about 33 in 2024, 2025 and 2026. R1 decays because its
365-day baseline catches up with the lower traffic. The "end" of the crisis in
R1 is a baseline artifact. See `r1_timeline.png`.

| Year | R1 mean | R1 sd | Lag-7 autocorrelation |
|---|---:|---:|---:|
| 2019 (from Jun 29) | 0.42 | 0.43 | 0.03 |
| 2020 | 0.74 | 0.72 | 0.28 |
| 2021 | 0.45 | 0.79 | 0.01 |
| 2022 | 0.27 | 0.35 | 0.04 |
| 2023 | 0.54 | 0.58 | 0.23 |
| **2024** | **3.73** | 1.52 | **0.73** |
| 2025 | 0.71 | 0.71 | 0.03 |
| 2026 (to Sep 6) | 0.76 | 0.82 | 0.15 |

A lag-7 autocorrelation near zero means today's R1 says almost nothing about
R1 in a week. That holds in every year except 2024.

## Protocol

- Target: `target_r1_t7`, the v1 target (R1 seven days ahead).
- Models: v1 Ridge and SVR (22 trimmed features), RF and XGBoost (104 features).
  Hyperparameters are those saved by the v1 notebooks. There is no per-pair tuning.
- StandardScaler fitted on each training window only, from the unscaled
  Phase 1 data.
- Training origins whose t+7 label lands after the training year are dropped.
- Two windows: **one year** (train on year Y only) and **expanding** (train on
  every year up to Y). The validation year is always Y+1. The pair 2021 → 2023
  is also run with one year of training.
- Baselines: training mean, persistence (R1 today) and the 28-day mean of R1.
- R² uses the validation year's own mean, so 0 means "no better than knowing
  that year's average in advance".

## Results (validation R²)

| Pair | Train mean | Persistence | 28-day mean | Ridge | SVR | RF | XGBoost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 → 2020 | -0.23 | -0.45 | **0.06** | -0.18 | -0.35 | -0.29 | -0.20 |
| 2020 → 2021 | -0.16 | -0.97 | -0.19 | -0.18 | -0.25 | **-0.10** | -0.42 |
| 2021 → 2022 | -0.23 | -0.89 | **-0.00** | -0.26 | -0.16 | -0.07 | -0.61 |
| 2021 → 2023 | -0.05 | 0.08 | 0.11 | -0.40 | **0.15** | -0.01 | 0.01 |
| 2022 → 2023 | -0.20 | 0.08 | **0.11** | -0.14 | -0.41 | -0.20 | -0.04 |
| 2023 → 2024 | -4.11 | 0.50 | **0.61** | -1.70 | -12.92 | -3.42 | -0.42 |
| 2024 → 2025 | -18.06 | -0.96 | **-0.00** | -0.15 | -0.41 | -2.18 | -1.24 |
| 2025 → 2026 | -0.01 | -0.60 | **0.09** | 0.00 | -0.04 | 0.00 | -0.09 |

The one-year window is shown. The expanding window tells the same story; see
`r2_by_pair.png` and `pair_scores.csv`. RMSE is in `pair_scores.csv`.

## Interpretation

1. **Calm years are unpredictable, not just the crisis.** On the five calm
   pairs, the best model R² is between -0.10 and +0.15. The 28-day mean is
   between -0.19 and +0.11. There is almost no week-ahead signal to learn.
2. **The crisis onset is unpredictable.** Nothing in 2023 training data
   anticipates January 2024 levels. Every model trained on 2023 underestimates
   2024 badly.
3. **Crisis persistence is predictable, but only from R1's history.** The
   28-day mean reaches R² 0.61 on 2024. All four models fail because `r1` and
   its rolling means are excluded from their feature sets.
4. **Crisis to calm is a regime shift.** The 2024 training mean is 3.73 and the
   2025 mean is 0.71. Models trained on 2024 carry the crisis level into 2025.

For the report: the v1 failure is not one cause. It combines a regime shift
(train on crisis, test on calm), a noise floor in calm years, and missing R1
history features. The claim "models do well in calm years" is not supported
by this check.

## Reproduction

```bash
.venv/bin/python 'Phase 2/src/year_pair_check.py'
```

- `pair_scores.csv`: R², RMSE, MAE and mean prediction per pair, window and method.
- `pair_info.csv`: training dates, row counts and target statistics per pair.
- `predictions.csv`: dated validation predictions.
- `summary.json`: crisis timeline, yearly statistics, notes and versions.
- `r1_timeline.png`, `r2_by_pair.png`: figures.
