"""Train the product's models from the bundled data and save them to models/.

    python train_models.py

Writes:
  models/ridge.joblib, models/svr.joblib   fitted scikit-learn pipelines (scaler + model)
  models/alert_cache.joblib                monthly Isolation Forest scores for the bundled news
  models/meta.json                         R1 bounds, hyperparameters, test metrics

Runs in about 20-40 seconds. The app calls this automatically if models/ is empty.
"""
import json
import time

import joblib
import pandas as pd

from monitor import alerts as A, config as C, models as M, pipeline as P


def main() -> dict:
    t0 = time.time()
    C.MODEL_DIR.mkdir(exist_ok=True)
    daily = P.merge(P.load_portwatch(C.PORTWATCH_CSV), P.load_news(C.NEWS_CSV))
    df, bounds = P.build_features(daily)

    mods = M.fit(df)
    joblib.dump(mods["ridge"], C.MODEL_DIR / "ridge.joblib")
    joblib.dump(mods["svr"], C.MODEL_DIR / "svr.joblib")

    raw = M.unclipped_predict(mods, df)
    test = df[(df.index > C.TRAIN_END) & df[C.TARGET].notna()]
    y = test[C.TARGET]
    test_metrics = {
        "ridge": M.metrics(y, raw.loc[test.index, "ridge"]),
        "svr": M.metrics(y, raw.loc[test.index, "svr"]),
        "baseline": M.metrics(y, pd.Series(mods["baseline"], index=y.index)),
    }

    sc = A.monthly_scores(df)
    joblib.dump(sc, C.MODEL_DIR / "alert_cache.joblib")

    meta = {
        "r1_bounds": bounds,
        "baseline_mean": mods["baseline"],
        "ridge_alpha": C.RIDGE_ALPHA,
        "svr_params": C.SVR_PARAMS,
        "features": C.FEATURES,
        "train_rows": int(((df.index <= C.TRAIN_END) & df[C.TARGET].notna()).sum()),
        "test_rows": int(len(test)),
        "data_first_day": str(df.index.min().date()),
        "data_last_day": str(df.index.max().date()),
        "test_metrics": test_metrics,
    }
    C.META_JSON.write_text(json.dumps(meta, indent=2))
    print(f"Trained on {meta['train_rows']} days, tested on {meta['test_rows']} days "
          f"in {time.time() - t0:.0f} s")
    for k, v in test_metrics.items():
        print(f"  {k:9s} test RMSE {v['RMSE']:.3f}  MAE {v['MAE']:.3f}  R2 {v['R2']:.3f}")
    return meta


if __name__ == "__main__":
    main()
