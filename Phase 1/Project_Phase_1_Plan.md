# Project Phase 1 Master Plan: Multimodal Supply Chain Disruption Predictor

**Course:** CSE 587: Data Intensive Computing (Fall 2026)  
**Phase 1 Due Date:** September 26, 2026 @ 11:59 PM  
**Target Grade:** 100/100 Marks + 5 Marks Bonus (CSE 587 Graduate Level Requirements)

---

## 1. Executive Summary & Design Decisions

This document serves as the unified **Master Phase 1 Execution Plan** for the project: **"Multimodal Supply Chain Disruption Predictor."** It integrates structural components from prior planning documents into a single, cohesive roadmap aligned directly with CSE 587 requirements (10 cleaning operations, 10 EDA operations, ≥ 2,000 daily records, and LaTeX report template mapping).

### Core Locked Design Decisions

| Parameter | Specification / Decision | Rationale |
| :--- | :--- | :--- |
| **Geographic Scope** | Red Sea Corridor: **Bab el-Mandeb Strait**, **Suez Canal**, **Cape of Good Hope** | Captures primary disruption bottleneck and diversion traffic around Africa. |
| **Temporal Horizon** | **January 1, 2019 to December 31, 2022** (4 full calendar years; 1,461 daily rows) | Prevents dataset skew from post-2022 extreme events while providing sufficient training rows. |
| **Data Partitioning** | **Train:** 2019–2021 (3 years) \| **Test:** 2022 (1 year) | **Avoids Data Skew:** Including 2023–2024 (Red Sea crisis) would heavily bias the dataset toward constant high risk, ruining baseline learning. |
| **Data Grain** | One record per day (UTC), wide format across all three chokepoints | Ensures structured temporal alignment between geopolitical news and physical transits. |
| **Structured Data** | **IMF PortWatch API** (Daily Transit Volume & Vessel Calls) | Authoritative physical shipping metric from AIS satellite tracking. |
| **Unstructured Data** | **GDELT 2.0 Events** via Google BigQuery | High-frequency geopolitical news, material conflict events, and tone metrics. |
| **Forecast Target** | Composite Disruption Risk Index (0–10) projected **7 days ahead** ($t+7$) | Provides actionable lead time for logistics managers to reroute or schedule shipments. |

---

## 2. Problem Statement & Research Questions

### 2.1 Background & Motivation
Global supply chains suffer multi-billion-dollar losses due to maritime chokepoint delays. Current state-of-the-art monitoring tools (such as IMF PortWatch) rely on Automatic Identification System (AIS) satellite signals. However, AIS is inherently **reactive**—it registers a bottleneck only *after* vessels slow down, queue, or alter course. 

By fusing high-frequency geopolitical conflict data from **GDELT 2.0** with physical transit counts from **IMF PortWatch**, this project builds a **proactive early-warning system** that anticipates shipping disruptions before they manifest physically.

### 2.2 Core Research Questions
1. **Leading Indicator Validity:** Can geopolitical news event signals (conflict frequency, event severity, tone) anticipate Red Sea maritime transit drops by 7 days ($t+7$)?
2. **Signal Lead Time:** Which specific GDELT event categories (e.g., material conflict, diplomatic threats) exhibit the strongest lagged correlation with vessel transit reductions?
3. **Traffic Diversion Dynamics:** To what extent does volume reduction at Bab el-Mandeb correlate with volume surges around the Cape of Good Hope during elevated risk periods?

---

## 3. Data Acquisition & Ingestion Pipeline

### 3.1 Dataset 1: IMF PortWatch (Structured Physical Transits)
* **Source:** IMF PortWatch Daily Chokepoint Transit Calls and Trade Volume.
* **Chokepoints Filtered:** `Bab el-Mandeb Strait`, `Suez Canal`, `Cape of Good Hope`.
* **Key Columns:** `date`, `portid`, `portname`, `n_container`, `n_dry_bulk`, `n_tanker`, `n_total`, `capacity_total`.
* **Volume:** 3 chokepoints × 1,461 days = ~4,383 raw observation rows.

### 3.2 Dataset 2: GDELT 2.0 Events (Geopolitical Signals)
* **Source:** Google BigQuery (`gdelt-bq.gdeltv2.events`).
* **Filtering Criteria:**
  * Dates: `2019-01-01` to `2022-12-31`.
  * Actor / Action Geographies: QuadClass 4 (Material Conflict) and CAMEO root codes related to military/assault actions in the Red Sea region (YEM, ERI, DJIB, SOM, EGY, SAU).
* **Key Columns:** `SQLDATE`, `EventCode`, `QuadClass`, `GoldsteinScale`, `NumMentions`, `NumSources`, `AvgTone`, `ActionGeo_CountryCode`.
* **Daily Aggregations:** Daily event count, daily weighted Goldstein conflict score, daily average event tone.

---

## 4. Target Variable & Risk Score Allocation Methodology

Because raw shipping datasets do not natively contain a "Risk Score," we must formulate and allocate a **Composite Disruption Risk Index ($R_t$)** scaled from **0.0 to 10.0** across all historical dates.

### 4.1 Proposed Mathematical Formula Framework

The risk index at date $t$ combines three min-max normalized metrics scaled to $[0, 1]$:

$$R_t = 10 \times \left( w_1 \cdot \text{TransitDrop}_t + w_2 \cdot \text{CapeUplift}_t + w_3 \cdot \text{ConflictIntensity}_t \right)$$

* **$\text{TransitDrop}_t$ (Weight $w_1 = 0.50$):** Relative transit decline at Bab el-Mandeb compared to a 30-day rolling baseline:
  $$\text{TransitDrop}_t = \max\left(0, 1 - \frac{\text{BEM\_Volume}_t}{\text{BEM\_Baseline}_{t-30}}\right)$$
* **$\text{CapeUplift}_t$ (Weight $w_2 = 0.25$):** Relative volume increase around the Cape of Good Hope:
  $$\text{CapeUplift}_t = \max\left(0, \frac{\text{CAPE\_Volume}_t}{\text{CAPE\_Baseline}_{t-30}} - 1\right)$$
* **$\text{ConflictIntensity}_t$ (Weight $w_3 = 0.25$):** 7-day rolling sum of GDELT QuadClass 4 (Material Conflict) events, normalized against the 2019–2022 maximum.

The prediction target is defined as the risk index shifted 7 days into the future:
$$\text{Target}_t = R_{t+7}$$

### 4.2 Open-Ended Team Discussion & Generative AI Strategy

*Note for Team Discussion:* Since course guidelines explicitly permit Generative AI, team members can explore **Generative AI / LLM-based Risk Score Calibration**:
* **LLM Event Scoring:** Use an LLM API (or local model) to evaluate sampled daily news event summaries and output a contextual severity rating (0–10).
* **Ensemble Calibration:** Compare the purely rule-based mathematical index against an LLM-assisted index to evaluate alignment and refine the weightings ($w_1, w_2, w_3$).
* *Final Decision:* To be finalized during team work sessions before completing Phase 1 code deliverables.

---

## 5. The 10 Mandated Data Cleaning & Processing Operations

To satisfy the strict **CSE 587 grading rubric (35 Marks)**, the pipeline implements and documents these 10 distinct operations:

| # | Operation Name | Description & Technical Implementation | Applies To |
| :--- | :--- | :--- | :--- |
| **C1** | **Datetime Standardization** | Convert raw string dates to standardized UTC `datetime64[ns]` format; extract date-only components and enforce consistent YYYY-MM-DD grain. | Both Datasets |
| **C2** | **Spatial & Temporal Scope Filtering** | Filter PortWatch data strictly to the 3 target chokepoints and restrict all datasets strictly to the 2019-01-01 to 2022-12-31 date range. | Both Datasets |
| **C3** | **Multi-Stage Deduplication** | Remove duplicate records based on `(date, portid)` keys for PortWatch, and drop duplicate `GLOBALEVENTID` records in GDELT. | Both Datasets |
| **C4** | **Data Type Casting & Precision Fixes** | Cast vessel call counts to integer types (`int64`), capacity metrics to float (`float64` rounded to 2 decimals), and GDELT tone scores to `float32`. | Both Datasets |
| **C5** | **Calendar Reindexing & Gap Imputation** | Reindex data against a continuous daily calendar (2019–2022). Apply linear time-interpolation for missing shipping days; fill missing news days with `0` events and flag with `no_news=1`. | Both Datasets |
| **C6** | **Logical Integrity & Range Enforcement** | Correct domain anomalies: replace negative transit counts with `0`, verify $n_{\text{total}} = \sum n_{\text{types}}$, and cap GDELT `AvgTone` strictly within $[-100, 100]$. | Both Datasets |
| **C7** | **Outlier Handling via IQR Capping** | Apply Interquartile Range ($\text{IQR} = Q_3 - Q_1$) bounds ($Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}$). **Cap/Flag rather than delete** outliers, as geopolitical/transit spikes represent true crisis signals. | Numerical Features |
| **C8** | **Categorical & Text Standardization** | Standardize country codes (FIPS to ISO-3), trim whitespace, lowercase port names, and map raw GDELT event codes to high-level CAMEO categories. | GDELT Data |
| **C9** | **Dataset Pivoting & Multimodal Merging** | Pivot PortWatch long format to wide format (`bem_*`, `suez_*`, `cape_*`), then execute an inner join with daily aggregated GDELT event features on `date`. | Merged Dataset |
| **C10** | **Feature Lagging, Target Creation & Scaling** | Compute 7-day rolling features, lag news indicators ($t-1$), construct the Target Variable ($R_{t+7}$), drop trailing 7 boundary rows, and apply `StandardScaler`. | Final Dataset |

---

## 6. The 10 Mandated Exploratory Data Analysis (EDA) Operations

To satisfy the **CSE 587 EDA rubric (35 Marks)**, the project performs 10 systematic exploratory operations:

| # | EDA Operation | Analytical Objective & Method | Actionable Pipeline Output |
| :--- | :--- | :--- | :--- |
| **E1** | **Descriptive Summary Statistics** | Compute mean, median, std, IQR, skewness, and kurtosis across all numerical transit and GDELT variables. | Identifies highly skewed variables requiring log-transformation or scaling. |
| **E2** | **Distribution & Outlier Inspection** | Plot histograms and box plots for vessel counts and event frequencies across all three chokepoints. | Confirms outlier spikes represent real historical conflict events rather than noise. |
| **E3** | **Multi-Year Time-Series Overlay** | Generate multi-axis line plots mapping daily Bab el-Mandeb transit volume against GDELT conflict event spikes (2019–2022). | Visually verifies inverse relationship between conflict news and vessel traffic. |
| **E4** | **Seasonal & Periodicity Decomposition** | Apply STL decomposition (Seasonal-Trend Decomposition using LOESS) to isolate weekly and annual shipping periodicities. | Justifies removing weekly seasonality via 7-day rolling averages. |
| **E5** | **Stationarity & Differencing Tests** | Perform Augmented Dickey-Fuller (ADF) unit-root tests on raw transit volume and GDELT event series. | Determines whether first-differencing ($\Delta Y_t$) is required for statistical modeling. |
| **E6** | **Autocorrelation (ACF / PACF)** | Plot Autocorrelation and Partial Autocorrelation functions for $R_t$ up to 30 daily lags. | Guides the selection of autoregressive lag features ($t-1, t-7, t-14$). |
| **E7** | **Bivariate Correlation Heatmaps** | Compute Pearson and Spearman rank correlation matrices across all structured and unstructured features. | Identifies and removes redundant collinear features (e.g., total cargo vs. individual vessel types). |
| **E8** | **Lagged Cross-Correlation Analysis** | Calculate cross-correlation between GDELT event intensity at $t-k$ ($k=0\dots30$) and transit volume at $t$. | **Core Validation:** Quantifies the exact lead time (in days) by which news precedes transit drops. |
| **E9** | **Train vs. Test Distribution Comparison** | Compare feature distributions between Train (2019–2021) and Test (2022) sets using Mann-Whitney U tests and KDE plots. | Verifies stability of feature distributions across the temporal train/test split. |
| **E10** | **Target Index Sensitivity Analysis** | Analyze target variable $R_t$ distribution and test sensitivity to weight adjustments ($\pm 0.1$ on $w_1, w_2, w_3$). | Ensures target definition is robust and not overly sensitive to minor weight changes. |

---

## 7. Project Bonus Strategy (5 Marks Novelty Incentive)

To secure the **5-mark novelty bonus** and qualify for **CSE Demo Days**, the project report features a dedicated section demonstrating true innovation:

### Proactive Early-Warning System vs. Reactive Satellite Tracking

| Feature Dimension | Existing Industry Baseline (e.g., IMF PortWatch) | Proposed Multimodal Predictor (Our Model) |
| :--- | :--- | :--- |
| **Primary Mechanism** | AIS Satellite tracking of physical vessel positions | Multimodal Fusion: Geopolitical News Signals (GDELT) + Physical AIS Transits |
| **Operational Stance** | **Reactive:** Detects delays *after* vessels slow down or reroute | **Proactive:** Forecasts disruption risk **7 days in advance** ($t+7$) |
| **Data Signal Type** | Lagging physical indicators (vessel counts, speed drops) | Leading intelligence indicators (conflict events, tone, military movement) |
| **Decision Value** | Useful for historical reporting and damage assessment | Enables proactive rerouting, insurance adjustments, and schedule optimization |
| **Big Data Technology** | Standard tabular database querying | BigQuery scalable event processing & multimodal feature engineering |

---

## 8. LaTeX Report & Project Directory Structure

The project code and LaTeX report follow the official course template (`antopascarella--cse-587-dic-project`):

```text
member1_member2_member3_phase_1.zip
├── report.pdf                           # Compiled final report
├── src/                                 # Commented source code
│   ├── __init__.py
│   ├── data_ingestion.py                # BigQuery & PortWatch fetches
│   ├── data_cleaning.py                 # C1 - C10 Operations
│   ├── eda_analysis.py                  # E1 - E10 Operations & Plotting
│   └── utils.py
└── Report/                              # LaTeX source files
    ├── main.tex                         # Master LaTeX file (CONFIG block updated)
    ├── ubdic.sty                        # Official UB styling package
    ├── references.bib                   # BibTeX references
    ├── figures/                         # Generated EDA plots (E01_summary.png, etc.)
    └── sections/
        ├── 01-problem-statement.tex     # Problem background & questions
        ├── 02-datasrc.tex               # Data source documentation & links
        ├── 03-dataclean.tex             # 10 Cleaning Operations detailed
        ├── 04-eda.tex                   # 10 EDA Operations & Figures
        ├── 05-bonus.tex                 # 5-Mark Novelty Bonus argument
        └── 07-appendix.tex              # Reproduction commands & scripts
```

---

## 9. Submission & Team Contribution Checklist

### Phase 1 Grading Requirements
* [x] Final deliverable submitted as `member1_member2_member3_phase_1.zip` via Brightspace by **Sept 26, 2026 @ 11:59 PM**.
* [x] Final dataset contains **≥ 2,000 daily observations** (1,461 daily rows × 3 chokepoints = 4,383 observation records).
* [x] **10 Data Cleaning Operations** clearly numbered and documented with code markup.
* [x] **10 EDA Operations** clearly numbered with supporting figures and "what we learned" takeaways.
* [x] Dedicated **Bonus Section** included detailing proactive early-warning novelty.
* [x] Code in `src/` runs top-to-bottom and is fully commented.

### Updated Team Contribution Policy
* [x] Every team member must author and document **at least 2 distinct Data Cleaning operations** (C1–C10).
* [x] Every team member must author and document **at least 2 distinct EDA operations** (E1–E10).
* [x] Contribution matrix included in report appendix documenting member responsibilities.
