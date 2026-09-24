"""Central configuration: paths, date bounds, chokepoint mapping, R1 weights.

Every tunable number in the pipeline lives here so the report can cite one
place. Changing the GDELT SQL or the LLM prompt requires bumping the matching
version suffix below, otherwise the read-through caches serve stale results.
"""
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]          # .../Phase 1
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"
LOG_DIR = ROOT / "logs"
FIG_DIR = ROOT / "Report" / "figures"
RESULTS_DIR = ROOT / "results"                       # tables + metrics.json for the report
TABLE_DIR = RESULTS_DIR / "tables"

PORTWATCH_CSV = DATA_RAW / "Daily_Chokepoints_Data_2019-2026.csv"
DISRUPTION_EVENTS_CSV = DATA_RAW / "disruption_events.csv"

GDELT_VERSION = "v2"                                 # bump when sql/gdelt_events.sql changes
GDELT_SQL = SQL_DIR / "gdelt_events.sql"
GDELT_CACHE = DATA_RAW / f"gdelt_events_2019_2026_{GDELT_VERSION}.parquet"

MERGED_PARQUET = DATA_PROCESSED / "daily_merged.parquet"
MODEL_READY_PARQUET = DATA_PROCESSED / "model_ready.parquet"
MODEL_READY_SCALED_PARQUET = DATA_PROCESSED / "model_ready_scaled.parquet"
METRICS_JSON = RESULTS_DIR / "metrics.json"

# ---------------------------------------------------------------- scope
START_DATE = pd.Timestamp("2019-01-01")
END_DATE = pd.Timestamp("2026-09-13")
TRAIN_END = pd.Timestamp("2024-12-31")               # last day of the training split
TEST_START = pd.Timestamp("2025-01-01")

# portid is NOT sequential in the source: map by id, never by position.
CHOKEPOINTS = {
    "chokepoint4": "bem",    # Bab el-Mandeb Strait
    "chokepoint1": "suez",   # Suez Canal
    "chokepoint7": "cape",   # Cape of Good Hope
}
CHOKEPOINT_NAMES = {
    "bem": "Bab el-Mandeb Strait",
    "suez": "Suez Canal",
    "cape": "Cape of Good Hope",
}

# PortWatch column groups
VESSEL_TYPES = ["container", "dry_bulk", "general_cargo", "roro", "tanker"]
CARGO_TYPES = VESSEL_TYPES[:4]                        # n_cargo = sum of these four
COUNT_COLS = [f"n_{t}" for t in VESSEL_TYPES] + ["n_cargo", "n_total"]
CAPACITY_COLS = [f"capacity_{t}" for t in VESSEL_TYPES] + ["capacity_cargo", "capacity"]

# ---------------------------------------------------------------- GDELT
# ActionGeo_CountryCode is FIPS 10-4. Mapped to ISO-3 in C5; codes not listed
# here become "OTH". The list covers the littoral states plus the places where
# Houthi-related events are most often located.
FIPS_TO_ISO3 = {
    "YM": "YEM", "SO": "SOM", "ER": "ERI", "DJ": "DJI",   # Bab el-Mandeb / Gulf of Aden
    "EG": "EGY", "SA": "SAU", "SU": "SDN",               # rest of the Red Sea coast
    "IS": "ISR", "US": "USA", "UK": "GBR", "IR": "IRN",  # Houthi campaign targets / backers
    "OS": "OCN",                                        # GDELT "Oceans (general)"
}
# Daily per-location counts (C9): the four littoral states, everything else pooled
GEO_FEATURES = ["YEM", "SOM", "DJI", "ERI"]

# Region rule (v2), mirrored from sql/gdelt_events.sql and re-enforced in C2:
# located in a littoral state, OR a Yemeni / Houthi actor anywhere, OR located
# on a named corridor waterway (flag geo_water, computed in-query).
LITTORAL_FIPS = ["YM", "ER", "DJ", "SO"]

# CAMEO EventRootCode -> high-level family (C5). Exhaustive over roots 01-20
# and aligned with the QuadClass boundaries (01-09 cooperation, 10-14 verbal
# conflict, 15-20 material conflict).
CAMEO_FAMILIES = {
    **{f"{i:02d}": "cooperate" for i in range(1, 10)},   # statements, appeals, consult, aid, yield
    **{f"{i:02d}": "threaten" for i in (10, 11, 12, 13)},  # demand, disapprove, reject, threaten
    "14": "protest",
    **{f"{i:02d}": "coerce" for i in (15, 16, 17)},      # force posture, reduce relations, coerce
    **{f"{i:02d}": "assault" for i in (18, 19, 20)},     # assault, fight, mass violence
}
CAMEO_FAMILY_ORDER = ["assault", "coerce", "threaten", "protest", "cooperate"]

# C9: viral-story cap on NumMentions / NumArticles, training-period percentile
MENTION_CAP_QUANTILE = 0.99

# C7: a news day below this share of the trailing median event count is a feed outage
NEWS_OUTAGE_RATIO = 0.2
NEWS_OUTAGE_WINDOW = 90

# ---------------------------------------------------------------- R1 target
BASELINE_WINDOW = 365
BASELINE_MIN_PERIODS = 180
W_TRANSIT_DROP = 0.65
W_CAPE_UPLIFT = 0.35
TARGET_HORIZON = 7                                   # predict R1 at t+7
NEWS_LAGS = [1, 3, 7]
SHORT_WINDOW = 7

# Known-event windows (E3, E9 shading). Sources in data/raw/disruption_events.csv
EVER_GIVEN = (pd.Timestamp("2021-03-23"), pd.Timestamp("2021-03-29"))
RED_SEA_CRISIS = (pd.Timestamp("2023-12-01"), pd.Timestamp("2024-06-30"))
DECLINE_2026 = (pd.Timestamp("2026-06-01"), END_DATE)

# E8 headline window
E8_WINDOW = (pd.Timestamp("2023-10-01"), pd.Timestamp("2024-03-31"))
MAX_LAG = 30

# E10 weight perturbation
WEIGHT_DELTA = 0.1
TOP_K = 50

# ---------------------------------------------------------------- R2 (bonus)
LLM_PROMPT_VERSION = "v2"                            # bump when the prompt changes
LLM_MODEL = "claude-haiku-4-5"                       # cheapest current-generation Claude; accepts temperature
LLM_MODEL_OPENROUTER = "anthropic/claude-haiku-4.5"  # same model, OpenRouter's id
LLM_SAMPLE_SIZE = 100
LLM_SAMPLE_SEED = 587
LLM_SCORES_CSV = DATA_PROCESSED / "llm_scores.csv"

RANDOM_SEED = 587
