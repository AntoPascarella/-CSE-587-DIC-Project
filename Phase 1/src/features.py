"""Feature engineering and target assembly (plan Sec. 6), run after C1-C10.

1. 7-day and 365-day trailing rolling means of the transit series.
2. Lagged news features at t-1, t-3, t-7 (where GDELT enters the model).
3. Baseline ratios feeding TransitDrop and CapeUplift.
4. R1 with training-period normalisation bounds, clipped to [0, 10].
5. Target = R1 shifted to t+7; drop the warm-up and the trailing 7 rows.
6. Split at 2024-12-31; StandardScaler fit on train only.

Leakage guards: every window is trailing (no center=True), the scaler and the
R1 bounds see training rows only, and the target is built from PortWatch alone.
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config, risk_index
from .utils import Metrics, get_logger

log = get_logger()

CPS = list(config.CHOKEPOINTS.values())
LAGGED_NEWS = ["news_events", "news_conflict_score", "news_tone_mean", "news_goldstein_mean",
               "news_material_conflict", "news_assault", "news_geo_yem",
               "news_maritime_conflict", "news_yemen_abroad_conflict"]
TARGET = f"target_r1_t{config.TARGET_HORIZON}"


def add_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Trailing 7-day and 365-day means of daily transits, plus the baseline ratio."""
    df = df.copy()
    for cp in CPS:
        s = df[f"{cp}_n_total"].astype("float64")
        df[f"{cp}_ma{config.SHORT_WINDOW}"] = s.rolling(config.SHORT_WINDOW,
                                                       min_periods=config.SHORT_WINDOW).mean()
        base = s.rolling(config.BASELINE_WINDOW, min_periods=config.BASELINE_MIN_PERIODS).mean()
        df[f"{cp}_ma{config.BASELINE_WINDOW}"] = base
        df[f"{cp}_ratio{config.BASELINE_WINDOW}"] = s / base
    return df


def add_news_lags(df: pd.DataFrame, cols=LAGGED_NEWS, lags=config.NEWS_LAGS) -> pd.DataFrame:
    """News at t-k for k in lags. shift(k) with k > 0 only looks backwards."""
    df = df.copy()
    for c in cols:
        for k in lags:
            df[f"{c}_lag{k}"] = df[c].shift(k)
    return df


def build_model_frame(merged: pd.DataFrame, m: Metrics):
    """Return (model_ready, components, r1_full).

    ``r1_full`` covers every calendar day with a valid baseline (used by EDA);
    ``model_ready`` is the 2,627-row frame with features at t and R1 at t+7.
    """
    df = add_rolling(merged)
    df = add_news_lags(df)

    comp = risk_index.components(merged)
    r1 = risk_index.compute_r1(merged, comp=comp)
    df = df.join(comp).assign(r1=r1)
    df[TARGET] = r1.shift(-config.TARGET_HORIZON)

    n_calendar = len(df)
    warmup = int(r1.isna().sum())
    df = df[r1.notna()]
    trimmed = int(df[TARGET].isna().sum())
    df = df[df[TARGET].notna()].copy()
    df["split"] = pd.Categorical(
        ["train" if d <= config.TRAIN_END else "test" for d in df.index], ["train", "test"])

    n_train, n_test = (df["split"] == "train").sum(), (df["split"] == "test").sum()
    bounds = risk_index.train_bounds(comp)
    m.log("features", calendar_days=n_calendar, warmup_rows=warmup, target_trim_rows=trimmed,
          final_rows=len(df), final_cols=df.shape[1], train_rows=n_train, test_rows=n_test,
          train_pct=100 * n_train / len(df), test_pct=100 * n_test / len(df),
          first_row=df.index.min(), last_row=df.index.max(),
          r1_bounds={c: {"min": bounds.at[c, "min"], "max": bounds.at[c, "max"]} for c in bounds.index},
          test_component_max=comp.loc[config.TEST_START:, ["transit_drop", "cape_uplift"]].max())
    log.info("Features: %d calendar days - %d warm-up - %d target trim = %d rows (%d train / %d test)",
             n_calendar, warmup, trimmed, len(df), n_train, n_test)
    return df, comp, r1


def scale(df: pd.DataFrame, m: Metrics) -> pd.DataFrame:
    """Standardise continuous features: fit on train rows, transform both splits."""
    exclude = {TARGET, "split"}
    flags = [c for c in df.columns if c.endswith(("imputed", "no_news", "news_outage"))]
    cols = [c for c in df.select_dtypes("number").columns if c not in exclude and c not in flags]
    train = df["split"] == "train"
    scaler = StandardScaler().fit(df.loc[train, cols])     # never fit_transform on the full frame
    out = df.copy()
    out[cols] = scaler.transform(df[cols])
    m.log("scaling", n_scaled_features=len(cols), fit_rows=int(train.sum()),
          test_mean_abs_after=float(out.loc[~train, cols].mean().abs().mean()))
    return out
