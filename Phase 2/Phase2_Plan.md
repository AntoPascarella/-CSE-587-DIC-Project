# Project Phase 2 Plan: Multimodal Supply Chain Disruption Predictor

**Course:** CSE 587: Data Intensive Computing (Fall 2026)  
**Phase 2 Due:** October 18, 2026 @ 23:59  
**Grading target:** 100/100  
**Outside-class requirement:** ≥ 2 of 6 algorithms (we have 3: RF, XGB, Prophet)

---

## 0. Locked Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Task framing | **Pure regression** (predict continuous R1 t+7) | Sufficient; binary classification not needed |
| Designated final model | **XGBoost** | Highest expected generalization; SHAP interpretability for all subsequent phases |
| Feature selection | **Split strategy**: trimmed ~25 features for linear models; full ~100 for tree/kNN | Methodologically cleanest; lets E7 collinearity finding show up empirically in tree importances |
| R2/LLM | **Not revisited** | Phase 1 bonus only; Pearson = -0.12, p = 0.24 — not significant; reviewer feedback acknowledged |
| Baseline to beat | Predict training-mean R1 ≈ 1.0 everywhere | Required by Phase 1 plan; any useful model must exceed this in R² on test set |

---

## 1. What Phase 1 Left Us

| Artifact | Key fact |
|---|---|
| `model_ready_scaled.parquet` | 2,627 rows × 107 features; 100 numeric scaled; StandardScaler fit on 2,013 train rows |
| Target `target_r1_t7` | Continuous 0-10; mean ≈ 1.0 overall, 0.73 on test (2025-2026) |
| Train split | 2019-06-29 → 2024-12-31 (2,013 rows) — contains the full 2024 Red Sea crisis |
| Test split | 2025-01-01 → 2026-09-06 (614 rows) — contains small 2026 BEM decline |
| **E6 key finding** | ACF lag-1 = **0.82**, lag-7 = 0.79 → strong autocorrelation; PACF significant at lags 1-15, 17, 24 |
| **E7 key finding** | `news_assault` ~ `news_material_conflict` ~ `news_conflict_score`: r ≥ 0.98 (CAMEO artifact) |
| **E8 headline** | `news_maritime_conflict` breakout 76 days before BEM 3σ drop — this is what Phase 2 must confirm survives ML |
| **E5 finding** | BEM/Suez: unit-root at level, stationary at 1st difference. News series: stationary. R1: unit-root at level, stationary at diff. |
| **E4 finding** | Weekly DoW spread 2-5% of mean; annual spread 26-28%; structural break 2024 dominates Cape seasonality |

---

## 2. Feature Sets

### 2.1 Trimmed Feature Set (~25 features) — for Ridge, SVR, Prophet

*Rationale*: Drops near-perfect duplicates (r ≥ 0.98) where multiple columns measure the same underlying CAMEO event count. This is a measurement artifact, not a genuine predictor, and the duplication destabilizes regression coefficients.

**Transit features (10):**
- `bem_n_total`, `suez_n_total`, `cape_n_total` (raw daily)
- `bem_ma7`, `suez_ma7`, `cape_ma7` (7-day trailing MA)
- `bem_ratio365`, `suez_ratio365`, `cape_ratio365` (baseline ratio — feeds R1 components)
- `drop_bem`, `drop_suez`, `transit_drop`, `cape_uplift` (R1 sub-components at t)

**News features (keep; drop near-duplicates):**
- ✅ `news_maritime_conflict` (Spearman with R1 = 0.37 — highest)
- ✅ `news_maritime_conflict_lag1`, `_lag3`, `_lag7`
- ✅ `news_conflict_score_lag7` (aggregate; use lag-7 per E8)
- ✅ `news_yemen_abroad_conflict_lag1`, `_lag7`
- ✅ `news_tone_mean_lag1`
- ❌ `news_assault` (r = 0.984 with `news_conflict_score` — drop)
- ❌ `news_material_conflict` (r = 0.991 with `news_assault` — drop)
- ❌ `news_assault_lag*`, `news_material_conflict_lag*` (same reason)

**Flag features (2):**
- `no_news`, `news_outage` (binary; not scaled)

### 2.2 Full Feature Set (~100 features) — for RF, XGB, kNN

All 100 scaled numeric columns from `model_ready_scaled.parquet`. The collinear features will receive near-zero importance in RF/XGB, empirically confirming the E7 finding. This is a clean report result: "Tree models assigned importance consistent with E7 collinearity — `news_maritime_conflict` dominated; `news_assault` and `news_material_conflict` each received < 1% importance."

---

## 3. The 6 Algorithms

### A1 — Ridge Regression ★ _In-class_

**Type:** Regularized linear regression  
**Features:** Trimmed set (~25)  
**Why:** Interpretable baseline. Signed coefficient of `news_maritime_conflict_lag7` is the simplest possible answer to RQ1 ("do news signals have non-zero weight at 7-day lag?"). Ridge α handles the residual collinearity.  
**Tuning:** α ∈ {0.01, 0.1, 1, 10, 100} via 5-fold TimeSeriesSplit CV.  
**Metrics:** MAE, RMSE, R² (train and test); predict-mean baseline comparison.  
**Visualizations:**  
  - Coefficient bar chart ranked by |coef| (top 20)  
  - Actual vs. predicted time series on test window (2025-2026)  

---

### A2 — Random Forest Regressor ★★ _Outside class_

**Type:** Bootstrap-aggregated decision trees  
**Features:** Full set (~100)  
**Why:** Handles the 2024 structural break without assuming linearity. Decision trees naturally isolate the regime-change pattern through split conditions (e.g., `cape_ratio365 > 1.5`). Feature importance directly answers RQ1 — and the empirical importance ranking will replicate the E7 collinearity finding.  
**Tuning:** `n_estimators` ∈ {100, 300}, `max_depth` ∈ {5, 10, None}, `min_samples_leaf` ∈ {10, 30}, `max_features` ∈ {'sqrt', 0.3}. TimeSeriesSplit CV.  
**Metrics:** MAE, RMSE, R², OOB error (train proxy).  
**Visualizations:**  
  - Feature importance bar chart (top 15)  
  - Actual vs. predicted time series on test window  
  - Partial dependence plot: `news_maritime_conflict_lag7` vs. predicted R1  
**Citation:** Breiman (2001), "Random Forests", *Machine Learning* 45(1).

---

### A3 — XGBoost Regressor ★★ _Outside class_ — **Designated Final Model**

**Type:** Gradient boosted trees  
**Features:** Full set (~100)  
**Why:** Strongest expected generalization on tabular data. Regularization (L1/L2 on leaf weights) prevents overfitting to the 2024 crisis. The 2026 test BEM decline (June-Sep 2026) is the real generalization test — a model that only memorized 2024 will not detect this. SHAP values provide the most rigorous feature attribution.  
**Tuning:** `n_estimators` ∈ {100, 300, 500}, `max_depth` ∈ {3, 5, 7}, `learning_rate` ∈ {0.01, 0.05, 0.1}, `subsample` = 0.8. Early stopping on a 2024 hold-out fold.  
**Metrics:** MAE, RMSE, R², SHAP feature importance.  
**Visualizations:**  
  - SHAP beeswarm plot (top 15 features, all test points)  
  - Actual vs. predicted time series on test window  
  - Learning curve (train vs. validation RMSE by boosting round)  
**Citation:** Chen & Guestrin (2016), "XGBoost: A Scalable Tree Boosting System", *KDD*.

---

### A4 — k-Nearest Neighbours Regressor ★ _In-class_

**Type:** Instance-based (lazy) regression  
**Features:** Full set (~100), already scaled  
**Why:** No training assumptions — finds "historical days that look like today." Given the 2026 BEM mini-decline, kNN retrieves training-set days with similar news-transit fingerprints. Useful diagnostic: if nearest neighbors to Sept-2026 days are all from 2024, the model is finding genuine analogs; if they are random, the signal is noise.  
**Tuning:** k ∈ {5, 10, 20, 50}, metric ∈ {Euclidean, Manhattan}. TimeSeriesSplit CV.  
**Metrics:** MAE, RMSE, R².  
**Visualizations:**  
  - Predicted vs. actual scatter plot (train=blue, test=orange)  
  - Neighbor retrieval table: 5 nearest training-set days to the 3 highest-R1 test days (illustrates interpretability)  

---

### A5 — Support Vector Regression (SVR) ★ _In-class_

**Type:** Kernel regression (margin-based)  
**Features:** Trimmed set (~25), scaled  
**Why:** Different inductive bias from trees. RBF kernel maps features into a high-dimensional space where a linear separator exists. With ~25 clean features and 2,013 training rows, SVR is computationally feasible. Provides an independent check: if SVR and Ridge agree, the linear relationship is robust; if SVR outperforms Ridge, non-linearity matters even in the trimmed feature space.  
**Tuning:** C ∈ {0.1, 1, 10}, ε ∈ {0.05, 0.1, 0.5}, kernel ∈ {rbf, linear}. TimeSeriesSplit CV.  
**Metrics:** MAE, RMSE, R², support vector count.  
**Visualizations:**  
  - Actual vs. predicted time series on test window  
  - Residual plot (predicted vs. residual) to check heteroscedasticity  

---

### A6 — Facebook Prophet ★★ _Outside class_

**Type:** Decomposable additive time-series model  
**Features:** Trimmed news lags as regressors (exogenous), trimmed set  
**Why:** Directly follows from E4 (weekly 2-5%, annual 26-28% seasonality) and handles the 2024 structural break via automatic changepoint detection. Prophet decomposes R1 into trend + weekly seasonality + annual seasonality + news regressors. The trend component will capture the 2024 level-shift; the regressor coefficient answers RQ1.  
**Specification:** `yearly_seasonality=True`, `weekly_seasonality=True`, `changepoint_prior_scale` ∈ {0.05, 0.1, 0.5}. Exogenous regressors: `news_maritime_conflict_lag7`, `news_conflict_score_lag7`. Fit on train rows; predict test rows.  
**Metrics:** MAE, RMSE, R², changepoint dates detected by Prophet (compare to known crisis dates).  
**Visualizations:**  
  - Prophet forecast plot with uncertainty bands on full timeline  
  - Component decomposition: trend, weekly, annual, regressor effects  
  - Detected changepoints overlaid on R1 timeline  
**Citation:** Taylor & Letham (2018), "Forecasting at Scale", *The American Statistician* 72(1).

---

## 4. Model Comparison Summary

A dedicated cross-model section in the report:

| Visualization | Purpose |
|---|---|
| Test-set comparison table (MAE, RMSE, R²) | Rank all 6 + predict-mean baseline |
| Predicted R1 overlay (all models, test window) | Visual inspection of generalization quality |
| Feature importance consensus (Ridge coef + RF imp + XGB SHAP) | Cross-model agreement on which news lags matter |
| Residual plots (all models) | Systematic bias check |

---

## 5. Research Question Connections

| RQ | Algorithm Evidence |
|---|---|
| **RQ1** (do news signals anticipate transit drops at t+7?) | Ridge: signed lag-7 coefficient; RF/XGB: feature importance for news lags; Prophet: exogenous regressor coefficient |
| **RQ2** (at what lag k does news correlate strongest?) | XGB SHAP: compare lag-1 vs. lag-3 vs. lag-7 SHAP magnitudes; E8 found lag-26-28 in onset window, lag-7 in design |
| **RQ3** (Red Sea drop ↔ Cape uplift diversion?) | Ridge: compare BEM/Suez vs. Cape ratio coefficients; RF PDP: `cape_ratio365` partial dependence |
| **RQ4** (LLM corroboration — de-emphasized) | Phase 1 bonus only; R2 Pearson = -0.12 (p=0.24) — not significant; not revisited in Phase 2 |

---

## 6. Leakage Guards (All Carry Forward from Phase 1)

- ✅ Use `model_ready_scaled.parquet` — scaler already fit on train only
- ✅ TimeSeriesSplit (5 folds, no shuffling) for all CV
- ✅ Prophet fit on train rows only; predict test rows (no overlap)
- ✅ kNN: StandardScaler already applied; no re-fitting on test
- ✅ XGB early stopping: use a 2024 validation fold (still inside train period), not test set
- ✅ Never evaluate on test until final comparison

---

## 7. Repository Structure for Phase 2

```
Phase 2/
├── 487 Phase 2 - Fall26.pdf      # spec
├── Phase2report.pdf              # final compiled report
└── src/
    ├── __init__.py
    ├── config_p2.py              # paths, hyperparameter grids, feature lists
    ├── features_p2.py            # trimmed vs. full feature set builder
    ├── models/
    │   ├── ridge_model.py        # A1: Ridge
    │   ├── rf_model.py           # A2: Random Forest
    │   ├── xgb_model.py          # A3: XGBoost — final model
    │   ├── knn_model.py          # A4: kNN
    │   ├── svr_model.py          # A5: SVR
    │   └── prophet_model.py      # A6: Prophet
    ├── evaluate.py               # shared metrics, predict-mean baseline
    ├── visualize_p2.py           # all Phase 2 figures
    ├── pipeline_p2.py            # top-level runner
    └── results_p2/               # metrics_p2.json, figures/
```

Dependencies to add to `requirements.txt`:
- `xgboost`
- `prophet`
- `shap`

---

## 8. Mark Allocation Checklist

| Item | Marks | Owner |
|---|---|---|
| 6 algorithms, each with visualization | 50 | — |
| — A1 Ridge + coef chart | ~8 | |
| — A2 RF + importance chart | ~8 | |
| — A3 XGB + SHAP + learning curve | ~10 | |
| — A4 kNN + scatter + neighbor table | ~8 | |
| — A5 SVR + residual plot | ~8 | |
| — A6 Prophet + decomposition | ~8 | |
| Justification, training, metrics, intelligence per algorithm | 50 | — |
| — Predict-mean baseline comparison | mandatory | |
| — Cross-model comparison table + overlay plot | — | |
| — Feature importance consensus | — | |
| — RQ connection in each algorithm write-up | — | |

---

## 9. Open Questions

1. **Prophet install**: Confirm `prophet` can be installed in the `.venv` (`pip install prophet`). It has compiled dependencies (Stan); on Windows it sometimes requires `pystan` pre-install.
2. **SHAP for XGBoost**: `pip install shap`. Confirm install OK.
3. **XGBoost validation fold**: The 2024 crisis occupies most of 2024 train data. A 6-month hold-out (July-Dec 2024) works well for early stopping without leaking test-set information.
4. **Report structure**: Should Phase 2 restate the Phase 1 data setup briefly (for standalone readability) or assume the reader has Phase 1? Recommend a 1-page data summary at the top.
5. **Assign algorithms to team members**: Each member should own ≥2 algorithms end-to-end (code + write-up).

---

## 10. Implementation Order (Suggested)

| Day | Work |
|---|---|
| Day 1 | `config_p2.py`, `features_p2.py`, `evaluate.py` (baseline + shared metrics) |
| Day 2 | A1 Ridge + A5 SVR (both use trimmed features, similar pipeline) |
| Day 3 | A2 RF + A4 kNN (both use full features) |
| Day 4 | A3 XGBoost + SHAP (install, tune, generate figures) |
| Day 5 | A6 Prophet (install test first; exogenous regressors) |
| Day 6 | Cross-model comparison table, overlay plots, report writing |
| Day 7 | Compile PDF, checklist, submit |
