# CSE 487/587 Project Phase 3: Scalable Data Processing with Spark and Databricks

**Project:** Forecasting Maritime Supply Chain Disruptions via Geopolitical News Intelligence

**Team:** Raghav Jethaliya, Antonio Pascarella

Phase 3 moves the Phase 1-2 project (IMF PortWatch transits + GDELT 2.0 news events, physical risk index R1 forecast seven days ahead) from pandas/scikit-learn to Apache Spark on Databricks. The data is organized into Bronze, Silver, and Gold Delta tables, and three Phase 2 models (Ridge, Random Forest, and GBT in place of XGBoost) are re-implemented with Spark MLlib. Full details, results, and the comparison with Phase 2 are in `report.pdf`.

## Contents of this ZIP

```
rjethali_apascare_phase3.zip
├── report.pdf
├── README.md
└── notebooks/
    ├── 01_bronze_layer.ipynb
    ├── 02_silver_layer.ipynb
    ├── 03_gold_layer.ipynb
    └── 04_mllib_models.ipynb
```

There is no `src/` folder: all code is in the notebooks, and each notebook starts with a Markdown cell stating its purpose, inputs, outputs, and assumptions. The raw data is not included (see _Data access_).

## Workspace and table locations

- **Platform:** Databricks workspace on serverless compute with Unity Catalog. Notebook 04 needs serverless **environment version 4 or higher** (Environment side panel).
- **Workspace folder:** `/Workspace/Shared/Phase3/` (notebooks in `/Workspace/Shared/Phase3/notebooks/`)
- **Access for team members:** the folder is shared between both team members, who can open and run all notebooks.
- **Catalog and schema:** `workspace.dic_phase3`
- **Volumes:** `/Volumes/workspace/dic_phase3/raw` (input files) and `/Volumes/workspace/dic_phase3/models` (saved models)
- No passwords, tokens, or other credentials are used in the notebooks or included in this ZIP.

All tables are managed Delta tables in `workspace.dic_phase3`. The row counts below were read back from Delta in the final run.

| Layer  | Table                    |      Rows | Columns | Notebook | Purpose                                                        |
| ------ | ------------------------ | --------: | ------: | -------- | -------------------------------------------------------------- |
| Bronze | `bronze_portwatch`       |     8,439 |      25 | 01       | Raw PortWatch rows (all columns as text) plus ingest metadata  |
| Bronze | `bronze_gdelt`           | 2,634,319 |      18 | 01       | Raw GDELT events plus ingest metadata                          |
| Silver | `silver_portwatch`       |     8,439 |      16 | 02       | One row per chokepoint per day, typed and de-duplicated        |
| Silver | `silver_gdelt_events`    | 2,634,319 |      19 | 02       | Clean, standardized events                                     |
| Silver | `silver_news_daily`      |     2,813 |      26 | 02       | One row per day of news features, outage days flagged          |
| Gold   | `gold_daily_merged`      |     2,813 |      65 | 03       | Daily merged chokepoint and news data (analysts, dashboards)   |
| Gold   | `gold_model_features`    |     2,627 |     108 | 03       | Model-ready features, R1, 7-day-ahead target, train/test split |
| Gold   | `gold_monthly_summary`   |        93 |       8 | 03       | Monthly summary used for the report figure                     |
| Gold   | `gold_model_metrics`     |         4 |       8 | 04       | Spark vs Phase 2 test metrics                                  |
| Gold   | `gold_model_predictions` |     2,456 |       4 | 04       | Test predictions of all four models (4 x 614 days)             |

Saved Spark ML pipelines (feature assembly, scaling where used, and model):

- `/Volumes/workspace/dic_phase3/models/ridge`
- `/Volumes/workspace/dic_phase3/models/random_forest`
- `/Volumes/workspace/dic_phase3/models/gbt`

To load one:

```python
from pyspark.ml import PipelineModel
model = PipelineModel.load("/Volumes/workspace/dic_phase3/models/ridge")
pred = model.transform(spark.table("workspace.dic_phase3.gold_model_features").filter("split = 'test'"))
```

Notebook 04 also saves, reloads, and re-scores each model and prints the maximum prediction difference (0.0 for all three).

## Data access

The two input files are the same files used in Phases 1 and 2. They are not included in the ZIP.

| File                                   | Source                                                                                                                                 | Format  | Size          |      Rows |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------- | ------------- | --------: |
| `Daily_Chokepoints_Data_2019-2026.csv` | IMF PortWatch, daily chokepoint transit data (Bab el-Mandeb, Suez Canal, Cape of Good Hope), https://portwatch.imf.org/                | CSV     | about 1.0 MB  |     8,439 |
| `gdelt_events_2019_2026_v2.parquet`    | GDELT 2.0 Event Database, extracted from Google BigQuery (`gdeltv2.events`) for the relevant regions and actors, 2019-2026, 16 columns | Parquet | about 31.9 MB | 2,634,319 |

To reproduce the run, obtain both files (the PortWatch CSV from the IMF PortWatch site, and the GDELT extract from BigQuery as described in the Phase 1 report) and upload them to `/Volumes/workspace/dic_phase3/raw/` with exactly these file names.

## Run order

Run the notebooks in this order, each from top to bottom. The notebooks share a settings cell (catalog, schema, date range, training end date 2024-12-31) at the top, and every table is written with `overwrite`, so any notebook can be re-run safely.

1. **`01_bronze_layer`**: run the first two cells (they create the schema and the `raw` and `models` volumes), upload the two input files to the `raw` volume, then run the rest. Writes `bronze_portwatch` and `bronze_gdelt`.
2. **`02_silver_layer`**: reads Bronze, writes `silver_portwatch`, `silver_gdelt_events`, and `silver_news_daily`.
3. **`03_gold_layer`**: reads Silver, writes `gold_daily_merged`, `gold_model_features`, and `gold_monthly_summary`, and reads back all tables.
4. **`04_mllib_models`**: reads `gold_model_features`, trains and evaluates Ridge, Random Forest, and GBT, saves the models, and writes `gold_model_metrics` and `gold_model_predictions`. The GBT search and final fit is the slowest part (about 10 minutes for the final fit alone on serverless).

## Expected results

Use these to check a re-run:

- Bronze: 8,439 PortWatch rows (0 malformed, 2,813 per chokepoint) and 2,634,319 GDELT rows.
- Silver: 23 GDELT outage days, mention cap 20, 2,813 daily news rows.
- Gold: 2,627 model rows, 2,013 train (2019-06-29 to 2024-12-31) and 614 test (2025-01-01 to 2026-09-06).
- Test results (MAE / RMSE / R2): baseline 0.724 / 0.837 / -0.205; Ridge 0.752 / 0.916 / -0.445; Random Forest 1.123 / 1.241 / -1.648; GBT 1.060 / 1.295 / -1.884.

Model fits with a fixed seed (42), but small differences from distributed execution or a different runtime version are possible.

## Dependencies

- Databricks serverless compute, environment version 4+, with Unity Catalog and permission to create a schema and volumes in the `workspace` catalog.
- PySpark (DataFrame API, `pyspark.ml`) and Delta Lake, both included in the Databricks runtime.
- Python 3.12 with `numpy`, `pandas`, and `matplotlib` (preinstalled; used only for small result tables and plots).
- No additional packages need to be installed.

## Notes

- All transformations use Spark DataFrame operations. `toPandas()` is used only for small result tables (93 monthly rows and 614 test predictions) for plotting.
- Linear SVR, kNN, Prophet, and the Isolation Forest experiment from Phase 2 were not re-implemented in Phase 3 (three models were required and implemented).
- The seven-day target horizon was not purged at the cross-validation folds or at the final train/test boundary (the last seven training targets use R1 from 2025-01-01 to 2025-01-07), as discussed in the report's limitations.
- Spark logs a warning that lag and rolling-window operations run in a single partition; this is expected for a 2,813-day series.

## Team contributions

- **Raghav Jethaliya:**
  - Built the Bronze and Silver notebooks (`01_bronze_layer`, `02_silver_layer`).
  - Ran the Delta read-back validation of all tables.
  - Implemented the Spark MLlib Random Forest and GBT models (notebook 04).
  - Wrote the report sections on the pipeline overview, Bronze, Silver, Delta validation, and the Random Forest and GBT models.
  - Phase 2: implemented the Random Forest and XGBoost models and the Isolation Forest sustained-news experiment.
- **Antonio Pascarella:**
  - Set up the Databricks workspace, catalog, and volumes.
  - Built the Gold notebook (`03_gold_layer`): features, R1, 7-day target, and monthly summary.
  - Implemented the Spark MLlib Ridge model and the saved-model reload checks (notebook 04).
  - Wrote the report sections on the Gold layer, Ridge, and the Phase 3 model comparison, and prepared this README and the submission ZIP.
  - Phase 2: implemented the Ridge and SVR models.
- **Both:** completed Phase 1 (dataset construction and exploratory analysis) together, reviewed the Phase 3 results, abstract, and conclusions, and checked the final submission together.
