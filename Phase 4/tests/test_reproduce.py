"""Checks that the product reproduces the Phase 1 features and Phase 2 results.

    python -m pytest tests -q      (or: python tests/test_reproduce.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor import alerts as A, config as C, models as M, pipeline as P  # noqa: E402


def frame():
    return P.build_features(P.merge(P.load_portwatch(C.PORTWATCH_CSV), P.load_news(C.NEWS_CSV)))[0]


def test_split_sizes():
    df = frame()
    known = df[df[C.TARGET].notna()]
    assert (known.index <= C.TRAIN_END).sum() == 2013          # Phase 1: 2,013 training days
    assert (known.index > C.TRAIN_END).sum() == 614            # Phase 1: 614 test days


def test_phase2_test_rmse():
    df = frame()
    mods = M.fit(df)
    raw = M.unclipped_predict(mods, df)
    te = df[(df.index > C.TRAIN_END) & df[C.TARGET].notna()]
    rmse = {k: M.metrics(te[C.TARGET], raw.loc[te.index, k])["RMSE"] for k in ("ridge", "svr")}
    base = M.metrics(te[C.TARGET], np.full(len(te), mods["baseline"]))["RMSE"]
    assert abs(rmse["ridge"] - 0.917) < 0.002                 # Phase 2 report: 0.917
    assert abs(rmse["svr"] - 0.906) < 0.002                   # Phase 2 report: 0.906
    assert abs(base - 0.837) < 0.001                          # Phase 2 report: 0.837


def test_news_alert_lead():
    df = frame()
    known = df[df[C.TARGET].notna()]
    al = A.alert_series(A.monthly_scores(known))
    eps = A.episodes(al["alert"], known["r1"].rolling(7).mean())
    true = eps[eps["outcome"] == "true alert"]
    assert len(true) == 1
    assert str(true.iloc[0]["start"]) == "2023-11-01" and true.iloc[0]["days"] == 136
    assert true.iloc[0]["warning lead (days)"] == 56


def test_upload_roundtrip(tmp_path=Path("/tmp")):
    """A PortWatch file with only the last 30 days extends the bundled history."""
    raw = pd.read_csv(C.PORTWATCH_CSV, encoding="utf-8-sig")
    raw = raw[raw["portid"].isin(C.CHOKEPOINTS)]
    raw["d"] = pd.to_datetime(raw["date"].str.replace("/", "-"))
    tail = raw[raw["d"] > raw["d"].max() - pd.Timedelta(days=30)].drop(columns="d")
    pw = P.combine(P.load_portwatch(C.PORTWATCH_CSV), P.load_portwatch(tail.to_csv(index=False).encode()))
    df, _ = P.build_features(P.merge(pw, P.load_news(C.NEWS_CSV)))
    assert df.index.max() == pd.Timestamp("2026-09-13")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
