"""Phase 2 models used by the product: Ridge and linear SVR on the 22 trimmed
features, plus the training-mean baseline they are compared against.

Both models predict R1 seven days ahead (R1 at t+7 from features at t).
Scaling is fitted on the training rows only, inside the pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import config as C


def make_models(alpha: float = C.RIDGE_ALPHA, svr_c: float = C.SVR_PARAMS["C"],
                svr_eps: float = C.SVR_PARAMS["epsilon"]) -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
        "svr": make_pipeline(StandardScaler(), SVR(kernel="linear", C=svr_c, epsilon=svr_eps)),
    }


def fit(df: pd.DataFrame, train_end=C.TRAIN_END, **params) -> dict:
    """Fit on rows up to train_end that have a known target. Returns fitted models + baseline."""
    tr = df[(df.index <= pd.Timestamp(train_end)) & df[C.TARGET].notna()]
    models = make_models(**params)
    for m in models.values():
        m.fit(tr[C.FEATURES], tr[C.TARGET])
    models["baseline"] = float(tr[C.TARGET].mean())
    return models


def predict(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Forecast of R1 at t+7 for every row (indexed by the origin day t)."""
    out = pd.DataFrame(index=df.index)
    for k in ("ridge", "svr"):
        out[k] = np.clip(models[k].predict(df[C.FEATURES]), 0, 10)
    out["baseline"] = models["baseline"]
    out["persistence"] = df["r1"]
    return out


def metrics(y, pred) -> dict:
    return {"MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred))}


def evaluate(preds: pd.DataFrame, df: pd.DataFrame, start, end=None) -> pd.DataFrame:
    """Error of each forecast on origins in [start, end] with a known target."""
    mask = (df.index >= pd.Timestamp(start)) & df[C.TARGET].notna()
    if end is not None:
        mask &= df.index <= pd.Timestamp(end)
    y = df.loc[mask, C.TARGET]
    rows = {C.MODEL_LABELS[k]: metrics(y, preds.loc[mask, k]) for k in preds.columns}
    out = pd.DataFrame(rows).T
    out["days"] = int(mask.sum())
    return out


def unclipped_predict(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Raw model output, used only to reproduce the Phase 2 metrics exactly."""
    return pd.DataFrame({k: models[k].predict(df[C.FEATURES]) for k in ("ridge", "svr")},
                        index=df.index)


def contributions(model, row: pd.Series) -> pd.Series:
    """Ridge only: coefficient x standardised value = R1 points each feature adds."""
    scaler, reg = model.named_steps["standardscaler"], model.named_steps["ridge"]
    z = (row[C.FEATURES].astype(float).to_numpy() - scaler.mean_) / scaler.scale_
    return pd.Series(reg.coef_ * z, index=C.FEATURES)


def coefficients(model) -> pd.Series:
    last = model.steps[-1][1]
    return pd.Series(np.ravel(last.coef_), index=C.FEATURES)
