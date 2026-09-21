# Project Phase 1 Plan: Multimodal Supply Chain Disruption Predictor

**Course:** CSE 587: Data Intensive Computing (Fall 2026)
**Phase 1 Due:** Saturday September 26, 2026 @ 23:59
**Target:** 100/100 + 5 bonus marks

This is the implementation document. Every number in it has been verified against the real
PortWatch file. Where a number still depends on the GDELT extract, it is marked as such.

---

## 1. Locked Decisions

| Parameter | Decision |
| :--- | :--- |
| **Window** | 2019-01-01 -> 2026-09-13 (2,813 days, the complete available record) |
| **Chokepoints** | Bab el-Mandeb Strait, Suez Canal, Cape of Good Hope |
| **Grain** | One row per day (UTC), wide across the three chokepoints |
| **Structured source** | IMF PortWatch daily chokepoint transits (local CSV) |
| **Unstructured source** | GDELT 2.0 Events via Google BigQuery |
| **Target** | Composite Disruption Risk Index R1, 0-10, physical only, shifted to t+7 |
| **Split** | Train 2019-01-01 -> 2024-12-31 - Test 2025-01-01 -> 2026-09-13 |
| **Row budget** | 2,813 calendar days - 179 warm-up - 7 target trim = **2,627 final rows** |
| **Train / test** | 2,013 train rows (76.6%) - 614 test rows (23.4%) |
| **LLM component** | Blind score R2 on a 100-day sample. Bonus material only, not in the target. |

**On the warm-up arithmetic.** The train date range 2019-01-01 to 2024-12-31 spans 2,192 calendar
days. With `min_periods=180` the 180th row is the first with a valid baseline, so 179 rows are
consumed and 2,013 remain usable. The 7-day target trim comes off the end of the record, so it
costs the test set: 621 test days become 614. Total 2,013 + 614 = 2,627.

**Why the full window.** Using everything requires no filter and no justification. 2019-2022
alone yields 1,461 rows, under the 2,000 minimum. More importantly, 2024 contains the only
large disruption in the dataset: Bab el-Mandeb traffic fell from 74 to 32.5 vessels/day and Suez
from 73.7 to 39.6, while Cape of Good Hope rose from 49 to 87. Excluding it would mean training a
disruption predictor on a period with no disruption.

**Why the split lands at end of 2024.** The regime change runs December 2023 to February 2024.
The training set must contain it, or the model has no example of what a disruption looks like.
No validation set in Phase 1, because nothing is trained yet.

**What the test window contains.** The 2024 reroute sits entirely in train, by design. The test
window is not empty: 171 of its 614 days score above 1.0, 52 above 2.0, and a fresh decline at
Bab el-Mandeb from 36.6 vessels/day in June 2026 to 26.5 in September lifts the monthly R1 mean
to 1.51 in August and 1.66 in September. Report this honestly as one large onset in train and one
small onset in test. In Phase 2, score every model against a predict-the-training-mean baseline,
so a model that outputs near-zero everywhere is visibly worthless.

---

## 2. Problem Statement & Research Questions

### 2.1 Motivation

Maritime chokepoint delays cost global supply chains billions annually. Monitoring tools such as
IMF PortWatch read Automatic Identification System (AIS) satellite signals, which register a
bottleneck only once vessels have already slowed, queued, or rerouted. They are reactive by
construction.

This project fuses geopolitical news signal from GDELT 2.0 with physical transit counts from IMF
PortWatch to forecast disruption seven days before it manifests physically.

### 2.2 Research Questions

1. **Leading indicator validity.** Do geopolitical news signals anticipate Red Sea corridor
   transit drops at a 7-day horizon?
2. **Lead time.** At what lag k does GDELT conflict intensity correlate most strongly with
   transit volume?
3. **Diversion dynamics.** How strongly does volume loss across the Red Sea corridor, at Bab
   el-Mandeb and Suez, map onto volume gain around the Cape of Good Hope?
4. **Independent corroboration.** Does an LLM reading a daily news digest, blind to our computed
   index, reach a comparable risk assessment?

Research question 1 is answerable only because the target is physical. See Sec. 4.2.

---

## 3. Data Acquisition

### 3.1 Dataset 1: IMF PortWatch

* File: `data/raw/Daily_Chokepoints_Data_2019-2026.csv` (8,439 rows, 21 columns).
* 3 chokepoints x 2,813 days, verified complete: no date gaps, no duplicates, no missing values.
* `n_total` reconciles exactly against the five vessel-type columns on all 8,439 rows.
* **The file is not sorted by date.** Chronological sorting is mandatory before any rolling
  computation and is cleaning operation C1.
* **`portid` is not sequential.** `chokepoint1` is Suez Canal, `chokepoint4` is Bab el-Mandeb
  Strait, `chokepoint7` is Cape of Good Hope. Map by `portid`, never by position.
* The file currently sits in `src/`. Move it to `data/raw/` before anything else. The 28-chokepoint
  source export is the one git is tracking today; track the three-chokepoint subset instead.

Note for the report: PortWatch is clean on the obvious axes, so C3 and parts of C7 will report
zero rows affected on this source. Report the zero honestly, it is a legitimate finding. Three
operations do bite: C4 cuts the frame's memory by 74%, C6 finds the capacity aggregates fail to
reconcile on 8,231 rows, and C8 removes 7 of the 21 columns as exactly derivable. The GDELT side
carries the rest.

### 3.2 Dataset 2: GDELT 2.0 Events

**Table:** `gdelt-bq.gdeltv2.events_partitioned`

Filter on the `_PARTITIONTIME` pseudo-column. Filtering on `SQLDATE` alone does **not** reduce
billed bytes, because `SQLDATE` is an ordinary column that BigQuery reads in full before
discarding rows.

**Run a dry run before the real query** and record the byte estimate in the report:

```bash
bq query --dry_run --use_legacy_sql=false < sql/gdelt_events.sql
```

The free tier is 1 TiB per month. `SOURCEURL` is a long string and will dominate the scan, so if
the dry run comes back large, drop it and use `NumSources` for the outlet count in the R2 digest.
Budget for two or three runs during development, not one.

**Country codes are FIPS 10-4, not ISO.** Yemen is `YM`, Somalia `SO`, Eritrea `ER`, Djibouti
`DJ`, Egypt `EG`, Saudi Arabia `SA`. Extract with FIPS and map to ISO-3 locally (C5).

**Columns:** `GLOBALEVENTID`, `SQLDATE`, `EventCode`, `EventRootCode`, `QuadClass`,
`GoldsteinScale`, `NumMentions`, `NumSources`, `NumArticles`, `AvgTone`, `ActionGeo_CountryCode`,
`Actor1CountryCode`, `Actor2CountryCode`, `SOURCEURL`.

**Severity weighting:** use `GoldsteinScale`, GDELT's expert-assigned -10 to +10 severity attached
to every CAMEO code. Do not hand-build a parallel mapping.

### 3.3 Design principle: filter in the cloud, clean locally

BigQuery reduces a very large event table to an event-level subset. All cleaning, normalisation
and daily aggregation happen locally in pandas.

Aggregating fully inside SQL would deliver a pristine daily table and leave nothing to demonstrate
for the cleaning rubric. Event-level extraction keeps deduplication, type casting, range
enforcement and code mapping as visible operations in our own code.

### 3.4 Caching (mandatory)

Every credentialled or paid step writes a file that is **committed to the repository**. The grader
must be able to clone and run the pipeline end to end with no GCP project and no API key.

| Cache file | Why committed |
| :--- | :--- |
| `data/raw/gdelt_events_2019_2026_v1.parquet` | Query needs GCP credentials and consumes free-tier quota on every run. |
| `data/processed/llm_scores.csv` | API calls cost money and are non-deterministic; committing freezes the numbers so report figures stay consistent. |

Ingestion functions use a read-through pattern: if the cache file exists, load and return;
otherwise run the query, write the cache, return. The SQL lives in `sql/gdelt_events.sql` as
provenance documentation.

**Cache invalidation.** Filenames carry a version suffix (`_v1`). Changing the SQL or the LLM
prompt without bumping the version is the most likely silent bug in this pipeline.

Format is Parquet, not CSV: preserves dtypes and compresses an event-level extract from roughly
100 MB to 10-15 MB, keeping the repo inside GitHub's limits.

Both cache files go in the submission zip as well as the repo, since the grader receives a zip.

---

## 4. Target Variable

### 4.1 Architecture

```
R1  (target)       rule-based, deterministic, physical only, fully reproducible
R2  (instrument)   LLM reading a daily news digest, BLIND to R1, 100-day sample
```

R1 is what Phase 2 trains on. R2 appears only in the bonus section as an independent
corroboration study.

**Why R2 is not blended into the target.** Showing an LLM a computed score and asking for a score
returns approximately that score, so any measured agreement would be an artifact of having
supplied the answer. Separately, folding LLM output into the target would make it stochastic and
dependent on a model version that may be deprecated.

### 4.2 R1 formula

$$R1_t = \mathrm{clip}\Big(10 \times \big(0.65 \cdot \text{TransitDrop}_t + 0.35 \cdot \text{CapeUplift}_t\big),\ 0,\ 10\Big)$$

* **TransitDrop**: mean of the two Red Sea gate drops,
  $\tfrac{1}{2}\left[\max(0,\ 1 - \text{BEM}_t / \text{BEM\_baseline}) + \max(0,\ 1 - \text{SUEZ}_t / \text{SUEZ\_baseline})\right]$
* **CapeUplift**: $\max(0,\ \text{CAPE}_t / \text{CAPE\_baseline} - 1)$

Each component is min-max normalised to [0,1] using **training-period bounds only**, then
weighted. Target is $R1_{t+7}$.

**R1 contains no news.** This is the central design decision and the report must defend it.

The target defines what we are predicting. The features define what we predict it from. If the
same information sits on both sides, no prediction is taking place. R1 answers "how disrupted is
the corridor," which is a physical fact about ships. News is evidence about that fact, not a
constituent of it. Defining risk partly by news volume would be like defining "did it rain" partly
by how many people posted about rain.

The mechanical consequence is why it matters. An earlier draft gave a Goldstein-weighted GDELT
conflict term 25% of the target. A model reading only news features would then be handed a quarter
of the answer by construction, and a strong result would partly restate our own definition rather
than demonstrate anything. Research question 1 would not be answerable. With R1 physical, news at
time t predicts measured shipping state at t+7, which is exactly the leading-indicator claim.

Nothing becomes less multimodal. GDELT is still acquired, cleaned through C5 and C9, merged in
C10, and supplies the lagged features listed in Sec. 6. E8 cross-correlates the two modalities and
is the headline figure. Multimodality lives in the features and the analysis, where it belongs.

The weight that decides how much news matters is the one Phase 2 learns from data. That estimate
is the deliverable. Fixing it by hand at 0.25 in the target would pre-answer the question.

**Why TransitDrop reads both gates.** Bab el-Mandeb and Suez are the two ends of one corridor:
a northbound vessel clearing Bab el-Mandeb transits Suez days later, so the two series move
together and averaging them measures the corridor rather than a single gate. Reading Bab
el-Mandeb alone left Suez pivoted in C10 and then unused, and made the index blind to a
Suez-only event. The Ever Given grounding drove Suez to a low of 2 vessels/day in March 2021
against a 2021 mean of 57.7, which a Bab el-Mandeb-only term could not see. Since E9 validates
R1 against that grounding, the index has to be able to register it.

Mean, not max. Taking the max of the two drops lets the eleven-day Ever Given closure crowd the
top-risk day list, putting 5 of the top 12 days in March 2021 and displacing the far larger 2024
regime change. The mean keeps 2024 dominant while still ranking Ever Given in the top 12.

**Baseline window: 365 days trailing, `min_periods=180`.**

A 30-day baseline catches up to a permanent level shift within a month, so the 2024 collapse
barely registers in the target:

```
TransitDrop yearly mean      30d      365d
2023                        0.052    0.039
2024                        0.080    0.334     <- 56% drop at Bab el-Mandeb, 46% at Suez
```

**Verified R1, computed on the real PortWatch file.** These are final numbers, not estimates, and
the code must reproduce them exactly:

```
R1 yearly mean   2019 0.42   2022 0.27   2024 3.73
                 2020 0.74   2023 0.54   2025 0.71
                 2021 0.45               2026 0.78

Top 12 R1 days:  ten in 2024, two in the Ever Given week of March 2021.
Red Sea crisis, 2023-12 to 2024-06:  peak 6.89, window mean 4.27.
Ever Given, March 2021:              peak 6.50, the 93.5th percentile of the record.
Test window 2025-2026:               mean 0.74, max 3.78, 171 of 614 days above 1.0.
```

The clip is a guard, not a correction. On this data no value leaves [0,10], because both test
component maxima sit below their train maxima. It stays in the formula because the bound would
otherwise be silently violated if the data were extended.

**Statement required in the report:** R1 measures the *onset* of disruption relative to the
preceding year's normal. It spikes during a transition and settles once the new level becomes the
baseline. This is the correct behaviour for a 7-day warning system, because there is nothing to
act on during a stable bad period. R1 is not a measure of absolute disruption level, and the
report must not describe it as one.

### 4.3 R2: blind LLM scoring

The LLM sees a generated daily digest and nothing else. It never sees R1, transit volumes, or any
previous day's score.

```
2024-02-12. 1,240 articles across 62 distinct outlets.
Material conflict events: 47 | mean Goldstein -6.1 | mean tone -4.2
Top event categories: assault (18), coerce (12), threaten (9)
Top actor countries: YEM, SAU, USA
```

Prompt asks for a 0-10 maritime disruption risk rating plus a one-sentence justification.

**Requirements:** `temperature = 0`; every response cached to `data/processed/llm_scores.csv`
keyed by date, storing the **raw response text** alongside the parsed number; both distributions
plotted before any comparison, since LLMs cluster 0-10 ratings on 3, 5 and 7 and R2 will have
compressed variance relative to R1.

With R1 now physical and R2 purely news-derived, the two estimates share no input. The comparison
in Sec. 8.2 is genuinely cross-modal: can a model reading only news recover the measured state of
the corridor?

### 4.4 Validating R1

There is no observed "true" risk anywhere in the data, so there is no loss function against which
weights can be optimised. Tuning the weights to improve downstream model fit would mean selecting
whichever target is easiest to predict. Two checks replace it.

**(a) Known-event check (E9).** Confirm R1 peaks during documented disruptions. The 2023-12 to
2024-06 Red Sea crisis and the March 2021 Ever Given grounding are the two clear cases in this
window. Both register: the crisis supplies ten of the top twelve R1 days and peaks at 6.89, Ever
Given supplies the other two and peaks at 6.50. State the asymmetry plainly. Ever Given was an
eleven-day blockage and the Red Sea crisis a permanent reroute, so R1 should rank the crisis
higher across the window, and it does. Record each event with a citable source in
`data/raw/disruption_events.csv`. Three to five verified events is sufficient; do not build a
large hand-labelled set.

**(b) Weight sensitivity (E10).** Perturb each weight by +/-0.1, recompute R1, and report how much
the set of top-risk days changes. The claim is that the index is robust to reasonable weight
choices, which is defensible. "We found the optimal weights" is not.

### 4.5 Leakage guards

| Guard | Rule |
| :--- | :--- |
| Sorting | Sort by date before any rolling computation (C1). The source file is unsorted. |
| Scaler | `StandardScaler` fit on train only, then `.transform()` on test. Never `fit_transform` on the full frame. |
| Rolling windows | Trailing only. `center=True` is forbidden anywhere in the feature path. |
| Normalisation bounds | Min-max bounds derived from the training period only. |
| Target horizon | Features at date t use information at or before t. Target uses t+7. Drop the trailing 7 rows. |
| Target purity | R1 is built from PortWatch only. No GDELT column may enter the target. |

---

## 5. The 10 Cleaning Operations (35 marks)

Target construction and feature engineering are documented separately in Sec. 6. They are
engineering steps, not cleaning steps.

| # | Operation | Implementation | Source |
| :--- | :--- | :--- | :--- |
| **C1** | **Chronological sorting and datetime standardisation** | Parse PortWatch `YYYY/MM/DD` strings and GDELT integer `SQLDATE` into UTC `datetime64[ns]` at day grain, then sort ascending. The PortWatch file ships unsorted, which would silently corrupt every rolling calculation. | Both |
| **C2** | **Scope filtering** | Restrict to the three chokepoints and to 2019-01-01 through 2026-09-13. GDELT filtering is partly executed in-query; the SQL is reproduced in the report as documentation. | Both |
| **C3** | **Deduplication** | Drop duplicates on `(date, portid)` for PortWatch and on `GLOBALEVENTID` for GDELT. Report counts removed per source. | Both |
| **C4** | **Type casting and memory reduction** | Vessel counts to `int16` (max observed 216), capacity to `int32` (max 11,292,704), `portid` and `portname` to `category`, `AvgTone` and `GoldsteinScale` to `float32`. Measured effect on PortWatch: **2.64 MB to 0.68 MB, a 74% reduction**. Report the before and after. Note the capacity columns ship as whole integers, so no decimal rounding applies. | Both |
| **C5** | **Categorical standardisation and code mapping** | Map GDELT FIPS 10-4 country codes to ISO-3 (`YM` to `YEM`, `SO` to `SOM`), group CAMEO `EventRootCode` into high-level families (assault, coerce, threaten, protest, cooperate), trim whitespace, normalise port names. | GDELT |
| **C6** | **Logical integrity and range enforcement** | Clip negative counts to 0, verify `n_total` against the sum of its components, reconcile the capacity aggregates against theirs, constrain `AvgTone` to [-100, 100], drop events where `NumMentions` < `NumSources`. | Both |
| **C7** | **Calendar reindexing and gap imputation** | Reindex against a continuous 2,813-day calendar. Trailing linear interpolation for missing shipping days with an `imputed=1` flag; missing news days filled with 0 and flagged `no_news=1`. Report counts. | Both |
| **C8** | **Redundant and derived column removal** | Drop columns carrying no information beyond what other columns hold: `year`, `month`, `day` (exactly reproduced by `date`), `ObjectId` (source row identifier, meaningless after the merge), `portname` (1:1 with `portid` once C5 has standardised it), `n_cargo` and `capacity_cargo` (exact sums of their four component columns). **21 to 14 columns on PortWatch.** State the perfect-collinearity argument. | Both |
| **C9** | **GDELT daily aggregation** | Collapse event-level records to daily features: event count, Goldstein-weighted conflict score, mean tone, distinct source count, per-category counts. Cap `NumMentions` and `NumArticles` at their training-period 99th percentile before aggregating, and flag the capped rows. | GDELT |
| **C10** | **Pivot and multimodal merge** | Pivot PortWatch long to wide (`bem_*`, `suez_*`, `cape_*`), inner-join with the daily GDELT frame on `date`. Report final row and column counts. | Merged |

**Why there is no outlier capping on the transit series.** An earlier draft used a $1.5\times$IQR
cap across all numeric columns. On these series it is the wrong tool and it damages the target.
Train-period fences put 462 Cape of Good Hope observations outside the bounds, 299 of them in the
test window, because shipping permanently rerouted around the Cape in 2024 and the new level is
not an error. Capping it would flatten the exact phenomenon the project studies, and running the
cap before Sec. 6 shifted the 2024 R1 mean by roughly half a point, so the capped pipeline would
not reproduce the numbers in Sec. 4.2.

The same objection applies to every distribution-shaped alternative. Per chokepoint the transit
counts are close to symmetric, with train-period skew of -0.20 at Bab el-Mandeb and 0.12 at Suez,
so a log transform is unjustified and `log1p` over-corrects several capacity columns past skew -2.
Cape's skew of 2.15 is bimodality from the regime change rather than a heavy tail. A series with a
structural break holds two populations, and reshaping its pooled distribution only disguises that.
The outlier question moves to E2, where it is reported as a finding.

Capping survives where it is genuinely warranted, in C9. A single viral story inflates
`NumMentions` and `NumArticles` for reasons that are a measurement artifact rather than a maritime
event, so a percentile cap there removes noise instead of signal. Same technique, two different
decisions, each justified. That contrast is good report material.

**Note on C6.** The vessel-count check passes on all 8,439 rows. The capacity check does not: the
stored `capacity` aggregate differs from `capacity_cargo + capacity_tanker` on 8,231 rows, and
`capacity_cargo` differs from the sum of its four components on 7,568 rows. Every difference is
between 1 and 4 tonnes and always positive, which identifies it as independent per-column rounding
in the source rather than a data error. Relative error stays below 0.001%. Recompute the
aggregates from their components so the frame is internally consistent, and report the finding.
It is the substantive PortWatch result in the cleaning section.

---

## 6. Feature Engineering and Target Assembly

Executed after C1-C10, documented as its own report subsection:

1. 7-day and 365-day trailing rolling means for transit series.
2. Lagged news features at t-1, t-3, t-7. This is where GDELT enters the model.
3. Baseline ratios feeding TransitDrop and CapeUplift (Sec. 4.2). TransitDrop needs the ratio for
   both Bab el-Mandeb and Suez, then their mean.
4. R1 construction with train-period normalisation bounds, clipped to [0,10].
5. Target shift to t+7, drop trailing 7 rows.
6. Split at 2024-12-31, then `StandardScaler` fit on train only.

Expected final shape: 2,627 daily rows, comfortably above the 2,000 minimum.

---

## 7. The 10 EDA Operations (35 marks)

Each produces at least one figure in `Report/figures/` named `E01_*.png` through `E10_*.png`, and
each gets an explicit "what we learned" sentence in the report.

| # | Operation | Method |
| :--- | :--- | :--- |
| **E1** | Descriptive summary statistics | Mean, median, std, IQR, skewness, kurtosis across all numeric features, computed per chokepoint rather than pooled. Pooling three chokepoints with different levels manufactures skew that is not there. |
| **E2** | **Distribution and Tukey outlier diagnostic** | Histograms and box plots per chokepoint and news feature, with train vs test KDE overlays on the same axes. Box plots carry Tukey's $1.5\times$IQR fences, and we report how many observations fall outside train-period fences, split by train and test. The result is the finding, not a cleaning trigger: 299 of 621 test-period Cape of Good Hope days sit outside the train fence, against 10 for Bab el-Mandeb and 1 for Suez. That is the post-2024 reroute showing up as a distribution shift, and it is direct evidence of the structural break. |
| **E3** | Multi-year time-series overlay | Dual-axis daily plot of Bab el-Mandeb and Suez transits against conflict event counts, 2019-2026, with the Red Sea crisis, the Ever Given window and the 2026 decline shaded. The 2024 divergence should be unmistakable. |
| **E4** | Seasonal decomposition | STL on transit volume to isolate weekly and annual periodicity. Report the measured day-of-week spread, which is only 2-5% of the mean, and say plainly whether that justifies 7-day smoothing or argues against it. Do not assume the answer. |
| **E5** | Stationarity testing | Augmented Dickey-Fuller on transit and news series. Determines whether differencing is required. Expect the structural break to complicate interpretation, and say so. |
| **E6** | Autocorrelation structure | ACF and PACF of R1 to 30 lags. Guides lag feature selection. |
| **E7** | Correlation heatmaps | Pearson and Spearman across all features. Identifies collinear redundancy and confirms the C8 drops were justified. |
| **E8** | **Lagged cross-correlation** | Cross-correlation of news intensity at t-k against transit volume at t, k = 0..30, with confidence bands. **Run this restricted to Oct 2023 - Mar 2024 first.** If conflict intensity spikes before the Bab el-Mandeb collapse, the project premise is validated with no model at all. This is the headline figure, and with R1 now physical it is a clean test rather than a circular one. |
| **E9** | Known-event validation of R1 | Check R1 peaks during the documented Red Sea crisis and the Ever Given grounding (Sec. 4.4a). Plot R1 with both windows shaded, and report where each event's peak falls in the percentile ranking of the whole record. |
| **E10** | Target sensitivity | Recompute R1 across +/-0.1 weight perturbations; measure stability of the top-risk day set via rank correlation. |

---

## 8. Bonus Section (5 marks)

**8.1 Proactive vs reactive.**

| Dimension | IMF PortWatch baseline | This project |
| :--- | :--- | :--- |
| Mechanism | AIS satellite vessel tracking | AIS transits fused with GDELT news signal |
| Stance | Reactive, detects delay after it occurs | Proactive, forecasts at t+7 |
| Signal type | Lagging physical indicator | Leading intelligence indicator |
| Decision value | Historical reporting | Rerouting, insurance, scheduling |

**8.2 Blind LLM corroboration.**

Two independent estimates of daily disruption risk: one a transparent formula over physical
transit data, one a language model reading a news digest with no sight of the first. They share no
input, which is what makes the agreement measurement meaningful. Then measure agreement.

Reported artefacts:

* Scatter of R1 against R2 with Pearson and Spearman correlation.
* Both distributions overlaid, with the variance-compression note from Sec. 4.3.
* **The 5 largest disagreements inspected manually**, with the model's justification quoted.
  This is the most interesting paragraph in the report regardless of which way the correlation goes.

A high correlation is independent corroboration. A low one is a genuine open question worth
stating honestly. Both are reportable; only a rigged comparison is not.

---

## 9. Repository Structure

```text
Phase 1/
|-- Project_Phase_1_Plan.md
|-- sql/
|   `-- gdelt_events.sql                    # provenance: the exact extraction query
|-- data/
|   |-- raw/
|   |   |-- Daily_Chokepoints_Data_2019-2026.csv
|   |   |-- gdelt_events_2019_2026_v1.parquet   # committed cache
|   |   `-- disruption_events.csv               # 3-5 verified events for E9
|   `-- processed/
|       |-- daily_merged.parquet
|       `-- llm_scores.csv                      # committed, freezes the LLM numbers
|-- src/
|   |-- __init__.py
|   |-- config.py                 # paths, date bounds, weights, BASELINE_WINDOW = 365
|   |-- ingest.py                 # PortWatch loader + read-through BigQuery cache
|   |-- clean.py                  # C1-C10, one function per operation
|   |-- features.py               # Sec. 6 engineering
|   |-- risk_index.py             # R1 + E9 + E10
|   |-- llm_scoring.py            # digest builder + cached blind scoring
|   |-- eda.py                    # E1-E10, each writes its figure
|   `-- utils.py
|-- notebooks/
|   `-- phase1_walkthrough.ipynb  # narrative run-through for the grader
|-- logs/
`-- Report/
    |-- main.tex
    |-- ubdic.sty
    |-- references.bib
    |-- figures/                  # E01_*.png ... E10_*.png
    `-- sections/
        |-- 01-problem-statement.tex
        |-- 02-datasrc.tex
        |-- 03-dataclean.tex
        |-- 04-eda.tex
        |-- 05-bonus.tex
        `-- 07-appendix.tex
```

Data moves out of `src/`. `src/` holds code only.

**`.gitignore`:**

```
.DS_Store
__pycache__/
*.pyc
.env
data/interim/
logs/*.log
*.bak
```

`data/raw/*.parquet` and `data/processed/llm_scores.csv` are deliberately **not** ignored. They
are the caches that make the pipeline runnable without credentials.

**Three fixes needed in `Report/main.tex` before submission:**

1. `\input{sections/07-appendix}` is currently commented out, so the appendix and the required
   contribution matrix will not appear in the compiled PDF. Uncomment it.
2. `\ubProjectTitle` still reads `Your Project Name Here`.
3. All three `\ubMember` lines still read `First Last` with placeholder person numbers.

---

## 10. Schedule

Six days, alongside other coursework. The LLM work is the only optional item.

| Date | Work | Owner |
| :--- | :--- | :--- |
| **Sun 20 - Mon 21** | Restructure folders, move the CSV to `data/raw/`. PortWatch loader + C1-C4. Dry-run then run the GDELT query, commit the cache. | |
| **Tue 22 - Wed 23** | C5-C10. Produce `daily_merged.parquet`. | |
| **Wed 23 - Thu 24** | R1 with the 365-day baseline. Reproduce the Sec. 4.2 verified numbers exactly as a correctness gate. E9 and E10. Confirm final row count is 2,627. | |
| **Thu 24** | *(optional)* Digest generator, blind LLM scoring on 100 days, agreement analysis. | |
| **Thu 24 evening** | Draft section 01, the problem statement. It carries 20 marks and is the section most likely to be written in a rush. | |
| **Fri 25** | E1-E8, generate all figures. Draft remaining report sections. | |
| **Sat 26** | LaTeX assembly, compile, contribution matrix, zip, submit before 23:59. | |

**Mark allocation, so nothing is under-resourced:**

| Deliverable | Marks | Where |
| :--- | :--- | :--- |
| Problem background | 10 | Sec. 2.1 to `01-problem-statement.tex` |
| Potential contribution | 10 | Sec. 2.1 to `01-problem-statement.tex` |
| Data sources, cited and linked | 10 | Sec. 3 to `02-datasrc.tex` |
| Cleaning, 10 operations | 35 | Sec. 5 to `03-dataclean.tex` |
| EDA, 10 operations | 35 | Sec. 7 to `04-eda.tex` |
| Bonus | 5 | Sec. 8 to `05-bonus.tex` |

**Cut list if behind, in order:**

1. R2 blind LLM scoring (Sec. 4.3 and 8.2). Section 8.1 stands on its own as a novelty argument,
   so the bonus section survives and some of the 5 marks remain reachable.
2. Depth of the E4 and E5 write-ups, not the operations themselves.

**Do not cut:** any of the 10 cleaning operations, any of the 10 EDA operations, E8, R1, or the
compiled PDF. 587 requires ten of each. Dropping an EDA operation costs marks out of the core 35,
unlike the LLM work, which only touches the bonus.

---

## 11. Submission Checklist

* [ ] Zip named `member1_member2_member3_phase_1.zip` on Brightspace by Sat Sep 26, 23:59.
* [ ] **The compiled PDF inside the zip is named `report.pdf`, not `main.pdf`.** The spec names the
      file explicitly and the stated penalty for submission-guideline failures is 3 marks.
* [ ] **The zip contains a `src/` directory with commented code files.** Also required by name.
* [ ] `Report/main.tex` fixes applied: appendix uncommented, project title set, members filled in.
* [ ] Final dataset >= 2,000 records (expect 2,627).
* [ ] 10 cleaning operations, numbered C1-C10, each with code and a stated effect.
* [ ] 10 EDA operations, numbered E1-E10, each with a figure and a "what we learned" line.
* [ ] R1 reproduces the verified numbers in Sec. 4.2.
* [ ] No GDELT column appears anywhere in the target.
* [ ] Bonus section present *(8.1 always; 8.2 if not cut)*.
* [ ] Data sources cited with links in `02-datasrc.tex`.
* [ ] Pipeline runs top to bottom from a clean clone with **no credentials**. Verify this.
* [ ] Caches included in the zip, since the grader gets a zip and not a clone.
* [ ] Every member authors >= 2 cleaning and >= 2 EDA operations, and contributes to every section.
* [ ] Contribution matrix in the appendix.

---

## 12. Open Items

1. Assign C and E operations to members; fill the owner column in Sec. 10.
2. Choose the LLM provider and model; record the exact model identifier in the report.
3. Find citable sources for the three to five events in `disruption_events.csv`.
4. Confirm the team is registered via Piazza.
