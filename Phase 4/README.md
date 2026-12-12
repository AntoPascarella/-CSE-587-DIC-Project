# Phase 4: Chokepoint Risk Monitor

**Project:** Forecasting Maritime Supply Chain Disruptions via Geopolitical News Intelligence
**Team:** Raghav Jethaliya, Antonio Pascarella (CSE 4/587, Fall 2026)

A Streamlit web app for shipping and supply-chain analysts. It shows how disrupted the
Red Sea route is today (the Phase 1 risk index R1, 0-10), what the Phase 2 models expect
seven days ahead, and whether news about the region shows a *sustained* anomaly, the
signal that came 56 days before the 2023 Red Sea traffic collapse. Users can upload
their own PortWatch export and news file, filter the history, and run what-if scenarios.

## Run it

```bash
cd phase4
python3 -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python train_models.py        # ~20-40 s: trains Ridge + SVR, scores news alerts
streamlit run app.py          # opens http://localhost:8501
```

If you skip `train_models.py`, the app trains itself on first start. Check the results:
`python tests/test_reproduce.py` (reproduces the Phase 1 split and Phase 2 test RMSE).

## Sharing it with a teammate

The whole app is this folder. Zip `phase4/` (without `models/`, it is rebuilt) and send it,
or push it to the project Git repo. Your teammate runs the three commands above.
For a quick look without installing anything, the screenshots used in the slides are in
`presentation/`.

## 6-minute demo script

1. **Overview** (≈50 s): R1 3.0 today, 7-day average 1.7, news alert on since 10 Sep 2026,
   Bab el-Mandeb 21% below normal. Read the summary paragraph.
2. **Your data** (≈30 s): sidebar → *Your data* → drop in the full PortWatch export
   (`-CSE-587-DIC-Project/Phase 1/data/raw/Daily_Chokepoints_Data.csv`, all 28 chokepoints).
   The line under the menu confirms the file's dates; every page updates.
3. **What-if** (≈30 s): *Start from* → *Red Sea crisis peak (Mar 2024)* → R1 5.0, forecasts 5.2-5.3.
   Drag Bab el-Mandeb back to 0%.
4. **History** (≈40 s): the shaded alert from 1 Nov 2023 sits before the event lines and the R1
   rise; click *false alarm* above the table: every one lasted 14 days or less.
5. **Model** (≈20 s): on 2025-26 the training-mean baseline has the lowest error.

## Using the app

| Page | What it shows | What you can change |
| --- | --- | --- |
| Overview | R1 today and this week, 7-day forecast, news alert, one-paragraph reading, R1 chart, traffic vs normal | Model and alert sensitivity (sidebar, *Settings*) |
| History | R1 with news-alert periods and verified events; alert episodes with outcomes | Period, forecast line, outcome filter |
| What-if | R1 and both forecasts for a traffic / news scenario | Presets, traffic vs normal per chokepoint, news levels |
| Model | Forecast errors, actual vs forecast, drivers of today's forecast | Evaluation period; retrain with own alpha, C and training end |
| About | Definitions, how to act on the alert, limits | |

Uploads and settings live in the sidebar (*Your data*, *Settings*) so they stay active on every page.

## Using your own data

**PortWatch (required for an upload).** Download the *Daily Chokepoint Transit Calls* CSV
from <https://portwatch.imf.org/>. The file needs the columns `date`, `portid`, `n_total`
(other columns are ignored). Rows for chokepoints other than `chokepoint4` (Bab el-Mandeb),
`chokepoint1` (Suez) and `chokepoint7` (Cape of Good Hope) are dropped. Missing days are
interpolated and flagged.

**News (optional).** One row per day with `date, news_maritime_conflict,
news_yemen_abroad_conflict, news_conflict_score, news_tone_mean` and optionally
`news_outage` (0/1). These are the GDELT daily aggregates built in Phase 1 (`src/clean.py`, C9).
Days without news use the trailing 28-day median and are flagged as outages, as in Phase 1.

Both templates can be downloaded from the sidebar. Keep *Add my files on top of the bundled
history* ticked unless your file covers at least a year: R1 compares each day with its
trailing 365-day average (at least 180 days).

## How the Phase 2 models are used

- **Linear SVR** (default; C = 1, epsilon = 0.1) and **Ridge** (alpha = 10), both on the 22
  trimmed Phase 2 features, chosen by 5-fold expanding-window time-series CV on 2019-2024.
  Trained on 2,013 days (29 Jun 2019 - 31 Dec 2024), scaler fitted on training days only.
- Test (614 days, 2025-2026): SVR RMSE 0.905, Ridge 0.916, training-mean baseline 0.837.
  No model beats the baseline, so the app shows the baseline next to every forecast and
  presents the forecast as context.
- **News alert:** the Phase 2 Isolation Forest (200 trees, refitted monthly on earlier days
  only; anomaly above the 95th percentile of past scores; alert when 3 of the last 7 days are
  anomalous). The sidebar lets users change the percentile and the 3-of-7 rule.
- Phase 3 Spark MLlib versions (Databricks) give the same Ridge result; the product uses the
  scikit-learn versions so it runs on a laptop with no cluster.

## Files

```
phase4/
├── app.py                 Streamlit user interface
├── train_models.py        trains and saves the models and the alert cache
├── monitor/
│   ├── config.py          every setting (R1 weights, split, hyperparameters)
│   ├── pipeline.py        PortWatch + news -> daily features, R1 and 7-day target
│   ├── models.py          Ridge / SVR / baseline, metrics, feature contributions
│   └── alerts.py          Isolation Forest news alert and episode labelling
├── data/                  bundled inputs in the same format users upload
├── models/                created by train_models.py
├── presentation/          slide deck (UB template) and app screenshots
├── .streamlit/config.toml light theme, rerun on save
├── tests/test_reproduce.py
└── tools/export_csv.py    one-off: exported the Phase 1 Parquet files to CSV
```
