"""Data pipeline: raw PortWatch CSV + daily news CSV -> daily features, R1 and target.

This is the Phase 1 cleaning and feature code reduced to the columns the
Phase 2 models use, so the app can process a file a user uploads.

    R1_t = clip(10 * (0.65 * TransitDrop_t + 0.35 * CapeUplift_t), 0, 10)

TransitDrop = mean of max(0, 1 - X_t / baseline_t) over Bab el-Mandeb and Suez,
CapeUplift = max(0, Cape_t / baseline_t - 1), baseline = trailing 365-day mean
(at least 180 days). Each component is min-max scaled with the training-period
bounds, which are saved in models/meta.json so new data is scored on the same scale.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import config as C


class InputError(ValueError):
    """Raised with a message that can be shown to the user as is."""


# ------------------------------------------------------------------ loading
def _read(src) -> pd.DataFrame:
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    df = pd.read_csv(src, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def load_portwatch(src) -> pd.DataFrame:
    """IMF PortWatch daily chokepoint export -> one row per day, n_total per chokepoint.

    Accepts the full export (all chokepoints) or a subset. Rows for other
    chokepoints are ignored; interior gaps are interpolated and flagged.
    """
    df = _read(src)
    need = {"date", "portid", "n_total"}
    if not need <= set(df.columns):
        raise InputError("PortWatch file must have the columns date, portid and n_total "
                         f"(found: {', '.join(df.columns[:12])}).")
    df["date"] = pd.to_datetime(df["date"].astype(str).str[:10].str.replace("/", "-"),
                                errors="coerce")
    df = df[df["portid"].isin(C.CHOKEPOINTS) & df["date"].notna()].copy()
    if df.empty:
        raise InputError("No rows for Bab el-Mandeb (chokepoint4), Suez (chokepoint1) "
                         "or the Cape of Good Hope (chokepoint7) were found.")
    df["cp"] = df["portid"].map(C.CHOKEPOINTS)
    df["n_total"] = pd.to_numeric(df["n_total"], errors="coerce")
    df = df.drop_duplicates(["date", "cp"], keep="last")
    wide = df.pivot(index="date", columns="cp", values="n_total")
    missing = [cp for cp in C.CPS if cp not in wide.columns]
    if missing:
        raise InputError("The file has no rows for: "
                         + ", ".join(C.CP_NAMES[m] for m in missing) + ".")
    cal = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    wide = wide.reindex(cal)
    out = pd.DataFrame(index=cal)
    for cp in C.CPS:
        s = wide[cp]
        out[f"{cp}_imputed"] = s.isna().astype(np.int8)
        out[f"{cp}_n_total"] = s.interpolate(limit_area="inside").ffill().bfill().round()
    out.index.name = "date"
    return out


def load_news(src) -> pd.DataFrame:
    """Daily news features: a date column plus the four NEWS_COLS (news_outage optional)."""
    df = _read(src)
    missing = [c for c in ["date", *C.NEWS_COLS] if c not in df.columns]
    if missing:
        raise InputError("News file is missing the columns: " + ", ".join(missing) + ".")
    df["date"] = pd.to_datetime(df["date"].astype(str).str[:10], errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates("date", keep="last").set_index("date").sort_index()
    out = df[C.NEWS_COLS].apply(pd.to_numeric, errors="coerce")
    out["news_outage"] = (pd.to_numeric(df["news_outage"], errors="coerce").fillna(0)
                          if "news_outage" in df else 0).astype(np.int8)
    return out


def combine(base: pd.DataFrame | None, new: pd.DataFrame | None) -> pd.DataFrame:
    """Overlay newly uploaded rows on the bundled history (new values win)."""
    if base is None:
        return new
    if new is None:
        return base
    out = new.combine_first(base)
    return out[base.columns.union(new.columns, sort=False)]


def merge(transits: pd.DataFrame, news: pd.DataFrame | None) -> pd.DataFrame:
    """Left-join news onto the transit calendar.

    Days without news (no file, or the file ends earlier) are treated as Phase 1
    treated GDELT outages: trailing 28-day median and news_outage = 1. They are
    also flagged news_missing so the app can say forecasts there use no fresh news.
    """
    df = transits.copy()
    if news is None:
        news = pd.DataFrame(index=df.index, columns=[*C.NEWS_COLS, "news_outage"], dtype=float)
    news = news.reindex(df.index)
    missing = news[C.NEWS_COLS].isna().any(axis=1)
    fill = news[C.NEWS_COLS].rolling(28, min_periods=1).median().ffill()
    for c in C.NEWS_COLS:
        df[c] = news[c].fillna(fill[c])
    df["news_outage"] = news["news_outage"].fillna(1).astype(np.int8)
    df.loc[missing, "news_outage"] = 1
    df["news_missing"] = missing.astype(np.int8)
    if df[C.NEWS_COLS].isna().all().all():
        # No news at all: neutral values, every day flagged.
        df[C.NEWS_COLS] = 0.0
    df[C.NEWS_COLS] = df[C.NEWS_COLS].fillna(0.0)
    return df


# ------------------------------------------------------------------ features and R1
def components(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling means, baseline ratios and the raw (unscaled) R1 components."""
    out = pd.DataFrame(index=df.index)
    for cp in C.CPS:
        s = df[f"{cp}_n_total"].astype(float)
        base = s.rolling(C.BASELINE_WINDOW, min_periods=C.BASELINE_MIN_PERIODS).mean()
        out[f"{cp}_ma7"] = s.rolling(C.SHORT_WINDOW, min_periods=C.SHORT_WINDOW).mean()
        out[f"{cp}_ma365"] = base
        out[f"{cp}_ratio365"] = s / base
    out["drop_bem"] = (1 - out["bem_ratio365"]).clip(lower=0)
    out["drop_suez"] = (1 - out["suez_ratio365"]).clip(lower=0)
    out["transit_drop"] = (out["drop_bem"] + out["drop_suez"]) / 2
    out["cape_uplift"] = (out["cape_ratio365"] - 1).clip(lower=0)
    return out


def train_bounds(comp: pd.DataFrame, train_end=C.TRAIN_END) -> dict:
    tr = comp.loc[:train_end, ["transit_drop", "cape_uplift"]].dropna()
    return {c: [float(tr[c].min()), float(tr[c].max())] for c in tr.columns}


def r1_from_components(transit_drop, cape_uplift, bounds: dict):
    """Works on scalars, arrays and Series (used by the what-if panel too)."""
    (td0, td1), (cu0, cu1) = bounds["transit_drop"], bounds["cape_uplift"]
    r1 = 10 * (C.W_TRANSIT_DROP * (transit_drop - td0) / (td1 - td0)
               + C.W_CAPE_UPLIFT * (cape_uplift - cu0) / (cu1 - cu0))
    return np.clip(r1, 0, 10)


def build_features(daily: pd.DataFrame, bounds: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Daily frame -> (features + r1 + target, bounds used).

    Rows before the 180-day baseline warm-up are dropped. The last seven rows
    keep NaN targets: they are the days the app forecasts.
    """
    df = daily.join(components(daily))
    if bounds is None:
        bounds = train_bounds(df)
    df["r1"] = r1_from_components(df["transit_drop"], df["cape_uplift"], bounds)
    df.loc[df["transit_drop"].isna() | df["cape_uplift"].isna(), "r1"] = np.nan
    for c, lags in {"news_maritime_conflict": (1, 3, 7), "news_conflict_score": (7,),
                    "news_yemen_abroad_conflict": (1, 7), "news_tone_mean": (1,)}.items():
        for k in lags:
            df[f"{c}_lag{k}"] = df[c].shift(k)
    df[C.TARGET] = df["r1"].shift(-C.HORIZON)
    df["r1_ma7"] = df["r1"].rolling(7, min_periods=1).mean()
    df = df[df["r1"].notna()].dropna(subset=C.FEATURES)
    df["split"] = np.where(df.index <= C.TRAIN_END, "train", "test")
    return df, bounds


def band(r1: float) -> str:
    for lo, hi, name in C.R1_BANDS:
        if lo <= r1 < hi:
            return name
    return "Severe"
