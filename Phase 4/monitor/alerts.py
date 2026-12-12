"""Sustained-news early-warning alert (Phase 2, experiment 7).

Each month an Isolation Forest is fitted on all EARLIER days of four news
series and scores the days of that month (so no day is judged with future
data). A day is an anomaly when its score is above the (1 - contamination)
quantile of the past scores; an alert is on when at least K of the last 7
days were anomalies. Alert days closer than 14 days merge into episodes.

The expensive part (the monthly fits) does not depend on the sensitivity
settings, so it is computed once and the thresholds are applied afterwards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config as C


def monthly_scores(news: pd.DataFrame, start=C.IF_START, n_trees=C.IF_TREES) -> dict:
    """Return per-day anomaly scores and, per month, the sorted past scores."""
    news = news[C.NEWS_COLS].astype(float)
    score = pd.Series(np.nan, index=news.index)
    month_of = pd.Series(pd.NaT, index=news.index)
    past = {}
    for m in pd.date_range(pd.Timestamp(start), news.index.max(), freq="MS"):
        train = news[news.index < m]
        rows = news[(news.index >= m) & (news.index < m + pd.offsets.MonthBegin(1))]
        if rows.empty or len(train) < 60:
            continue
        f = IsolationForest(n_estimators=n_trees, random_state=C.SEED).fit(train)
        past[m] = np.sort(-f.score_samples(train))
        score.loc[rows.index] = -f.score_samples(rows)
        month_of.loc[rows.index] = m
    return {"score": score, "month": month_of, "past": past}


def alert_series(sc: dict, contamination=C.CONTAMINATION, k=C.PERSIST_K, w=C.PERSIST_W) -> pd.DataFrame:
    """Anomaly flag, persistent alert flag and anomaly strength for every day."""
    score, month = sc["score"], sc["month"]
    q = {m: np.quantile(p, 1 - contamination) for m, p in sc["past"].items()}
    sd = {m: p.std() for m, p in sc["past"].items()}
    thr = month.map(q).astype(float)
    anomaly = (score > thr).astype(float).where(score.notna())
    excess = (np.maximum(0.0, score - thr) / month.map(sd).astype(float)).where(score.notna())
    persist = (anomaly.rolling(w).sum() >= k).astype(float)
    persist[anomaly.rolling(w).count() < w] = np.nan
    return pd.DataFrame({"score": score, "threshold": thr, "anomaly": anomaly,
                         "excess": excess, "alert": persist})


def episodes(alert: pd.Series, r1_ma7: pd.Series, level: float = 2.0,
             gap: int = C.EPISODE_GAP) -> pd.DataFrame:
    """Merge alert days into episodes; label each by what R1 did 30-90 days later."""
    on = alert[alert == 1].index
    eps = []
    for d in on:
        if eps and (d - eps[-1][1]).days <= gap:
            eps[-1][1] = d
        else:
            eps.append([d, d])
    rows = []
    for s, e in eps:
        at_start = float(r1_ma7.get(s, np.nan))
        after = r1_ma7[(r1_ma7.index >= s + pd.Timedelta(days=30))
                       & (r1_ma7.index <= s + pd.Timedelta(days=90))]
        first = r1_ma7[(r1_ma7.index >= s) & (r1_ma7 > level)]
        if at_start > level:
            kind = "R1 already high"
        elif len(after) == 0:
            kind = "too recent to judge"
        elif (after > level).any():
            kind = "true alert"
        else:
            kind = "false alarm"
        rows.append({"start": s.date(), "end": e.date(), "days": (e - s).days + 1,
                     "R1 at start": round(at_start, 2),
                     "max R1 30-90 days later": round(float(after.max()), 2) if len(after) else None,
                     "warning lead (days)": int((first.index[0] - s).days)
                     if kind == "true alert" and len(first) else None,
                     "outcome": kind})
    return pd.DataFrame(rows)
