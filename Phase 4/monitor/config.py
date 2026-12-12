"""Settings shared by the Phase 4 app, the training script and the tests.

Every number here comes from Phase 1 (R1 definition, split) or Phase 2
(selected hyperparameters, alert detector). Change them here only.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

PORTWATCH_CSV = DATA_DIR / "portwatch_chokepoints.csv"   # raw IMF PortWatch export format
NEWS_CSV = DATA_DIR / "news_daily.csv"                    # daily GDELT news features
EVENTS_CSV = DATA_DIR / "disruption_events.csv"           # verified events for chart markers
META_JSON = MODEL_DIR / "meta.json"

# ---------------------------------------------------------------- chokepoints
# PortWatch portid is not sequential: map by id, never by position.
CHOKEPOINTS = {"chokepoint4": "bem", "chokepoint1": "suez", "chokepoint7": "cape"}
CP_NAMES = {"bem": "Bab el-Mandeb", "suez": "Suez Canal", "cape": "Cape of Good Hope"}
CPS = list(CHOKEPOINTS.values())

# ---------------------------------------------------------------- split and R1 (Phase 1)
TRAIN_START = pd.Timestamp("2019-01-01")
TRAIN_END = pd.Timestamp("2024-12-31")
BASELINE_WINDOW = 365
BASELINE_MIN_PERIODS = 180
SHORT_WINDOW = 7
W_TRANSIT_DROP = 0.65
W_CAPE_UPLIFT = 0.35
HORIZON = 7
TARGET = "target_r1_t7"

# ---------------------------------------------------------------- news input
# The only news columns the models and the alert detector read.
NEWS_COLS = ["news_maritime_conflict", "news_yemen_abroad_conflict",
             "news_conflict_score", "news_tone_mean"]
NEWS_LABELS = {
    "news_maritime_conflict": "Maritime conflict events",
    "news_yemen_abroad_conflict": "Yemeni-actor conflict events abroad",
    "news_conflict_score": "Conflict score",
    "news_tone_mean": "Average news tone",
}

# ---------------------------------------------------------------- models (Phase 2)
FEATURES = [
    "bem_n_total", "suez_n_total", "cape_n_total",
    "bem_ma7", "suez_ma7", "cape_ma7",
    "bem_ratio365", "suez_ratio365", "cape_ratio365",
    "drop_bem", "drop_suez", "transit_drop", "cape_uplift",
    "news_maritime_conflict", "news_maritime_conflict_lag1",
    "news_maritime_conflict_lag3", "news_maritime_conflict_lag7",
    "news_conflict_score_lag7",
    "news_yemen_abroad_conflict_lag1", "news_yemen_abroad_conflict_lag7",
    "news_tone_mean_lag1", "news_outage",
]
RIDGE_ALPHA = 10.0                               # 5-fold time-series CV, Phase 2
SVR_PARAMS = {"kernel": "linear", "C": 1.0, "epsilon": 0.1}
MODEL_LABELS = {"svr": "Linear SVR", "ridge": "Ridge", "baseline": "Training-mean baseline",
                "persistence": "R1 today (no change)"}

# ---------------------------------------------------------------- news alert (Phase 2, experiment 7)
IF_START = pd.Timestamp("2020-01-01")            # first month scored
IF_TREES = 200
CONTAMINATION = 0.05                              # anomaly = above the 95th percentile of past scores
PERSIST_K, PERSIST_W = 3, 7                       # alert = at least 3 anomaly days in the last 7
EPISODE_GAP = 14                                  # alert days closer than this merge into one episode
SEED = 42

# ---------------------------------------------------------------- display bands for R1 (0-10)
R1_BANDS = [(0, 2, "Normal"), (2, 4, "Elevated"), (4, 10.01, "Severe")]
