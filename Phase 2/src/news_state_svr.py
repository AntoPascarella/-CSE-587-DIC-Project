"""News-state extension: a delayed Isolation Forest news state for the v1 SVR.

Run from the repository root:
    .venv/bin/python 'Phase 2/src/news_state_svr.py'

Question: the v1 models fail on R1 at t+7. Phase 1 (E8) found maritime-conflict
news breaking out ~76 days before the Bab el-Mandeb drop. Does a sustained
news-anomaly state, aligned 30-90 days back, help the v1 SVR recognize the
2024 crisis regime, and does it act as an early warning?

Design (fixed before running; nothing here is tuned on results):
  - Isolation Forest on 4 daily news series, refit at the start of every month
    on news rows strictly before that month. Alert = score above the training
    95th percentile. Persistent alert = >= 3 alert days in the last 7.
  - State features use persistent alerts from t-90..t-30, recent alert share,
    and a recovery signal (old pressure x quiet recent news).
  - SVR: v1 features and saved hyperparameters (linear, C=1, eps=0.1).
    StandardScaler fitted on each training window only.
  - Frozen: one fit on labels known by 2022-12-31. Rolling: refit every 30
    days from 2023-01-01 on labels known before the block starts (7-day purge).
  - Controls: rolling SVR + R1 history (with and without the news state), and
    a placebo that circularly shifts the news state by a random offset.

Post-hoc variant (added after the pre-specified run, for a stated mechanical
reason, not chosen on scores): the pre-specified state is standardized on
training windows where it is almost always 0, so crisis values land tens of
standard deviations out and the linear SVR extrapolates to R1 forecasts of
10-25. The "_b" variant puts the same state in fixed [0, 1] units
(pressure x -> x / (1 + x); shares unchanged) and passes it to the SVR
unscaled. Both variants are reported.

Evaluation origins 2023-01-01 .. 2026-09-06. This is a separate walk-forward
protocol, not the v1 static 2025-26 test split; its numbers are not comparable
with the v1 test table. The 30-90 day window comes from E8, which looked at
this same crisis, so the crisis-period results are not an independent test.
"""
from importlib.metadata import version
import json
from pathlib import Path

from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


P2 = Path(__file__).resolve().parents[1]
RAW = P2.parent / "Phase 1" / "data" / "processed" / "model_ready.parquet"
OUT = P2 / "results" / "news_state_svr"
TARGET = "target_r1_t7"
HORIZON = 7
V1_SVR = json.loads((P2 / "results" / "svr_metrics.json").read_text())
SVR_PARAMS = V1_SVR["best_params"]   # linear, C=1, eps=0.1 from 03_svr.ipynb

# Isolation Forest news state
NEWS_COLS = ["news_maritime_conflict", "news_yemen_abroad_conflict",
             "news_conflict_score", "news_tone_mean"]
IF_START = pd.Timestamp("2020-01-01")   # first fit sees 2019-06-29 .. 2019-12-31
CONTAMINATION = 0.05
PERSIST_K, PERSIST_W = 3, 7
LAG_NEAR, LAG_FAR = 30, 90              # state window t-90 .. t-30
RECENT = 14
STATE_COLS = ["if_pressure_mean_30_90", "if_pressure_max_30_90",
              "if_alert_share_30_90", "if_alert_share_recent14", "if_recovery_signal"]
BOUNDED_COLS = [f"{c}_b" for c in STATE_COLS]

# Walk-forward
EVAL_START = pd.Timestamp("2023-01-01")
REFIT_EVERY = 30
R1_HIST = ["r1", "r1_ma7", "r1_ma28"]

# Placebo and bootstrap
N_PLACEBO = 50
MIN_SHIFT = 365
N_BOOT = 2000
BLOCK = 28
SEED = 42

PERIODS = {
    "2023_onset": ("2023-01-01", "2023-12-31"),
    "high_crisis": ("2024-01-01", "2024-07-31"),
    "recovery": ("2024-08-01", "2025-02-28"),
    "post_crisis": ("2025-03-01", "2026-09-06"),
    "all": ("2023-01-01", "2026-09-06"),
}
# Early-warning window: origins whose t+7 targets span the R1 jump (2023-12-16).
ONSET_WINDOW = ("2023-12-01", "2024-01-31")
RECOGNITION_FROM = pd.Timestamp("2023-10-01")
RECOGNITION_LEVELS = (2.0, 3.0)

# Light-mode chart tokens (reference palette), as in year_pair_check.py.
INK, INK_2, MUTED, RULE = "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
BLUE, ORANGE, AQUA, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#f0efec"

LABELS = {
    "frozen_svr": "Frozen SVR",
    "rolling_svr": "Rolling SVR",
    "frozen_svr_news": "Frozen SVR + news state",
    "rolling_svr_news": "Rolling SVR + news state",
    "rolling_svr_r1hist": "Rolling SVR + R1 history",
    "rolling_svr_r1hist_news": "Rolling SVR + R1 history + news state",
    "frozen_svr_news_b": "Frozen SVR + bounded news state",
    "rolling_svr_news_b": "Rolling SVR + bounded news state",
    "rolling_svr_r1hist_news_b": "Rolling SVR + R1 history + bounded news state",
    "trailing7": "Trailing 7-day R1 (baseline)",
    "persistence": "R1 today (baseline)",
}


def metrics(y, pred):
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(root_mean_squared_error(y, pred)),
        "R2": float(r2_score(y, pred)),
        "pred_mean": float(np.mean(pred)),
        "actual_mean": float(np.mean(y)),
        "n": int(len(y)),
    }


# ---------------------------------------------------------------- news state

def if_scores(news, start=IF_START):
    """Monthly expanding-window Isolation Forest. Each month is scored by a model
    fitted only on news rows before that month."""
    alert = pd.Series(np.nan, index=news.index)
    excess = pd.Series(np.nan, index=news.index)
    for m in pd.date_range(start, news.index.max(), freq="MS"):
        train = news[news.index < m]
        rows = news[(news.index >= m) & (news.index < m + pd.offsets.MonthBegin(1))]
        if rows.empty:
            continue
        f = IsolationForest(n_estimators=200, contamination=CONTAMINATION,
                            random_state=SEED).fit(train)
        s_train = -f.score_samples(train)       # higher = more anomalous
        q = np.quantile(s_train, 1 - CONTAMINATION)
        s = -f.score_samples(rows)
        alert.loc[rows.index] = (s > q).astype(float)
        excess.loc[rows.index] = np.maximum(0.0, s - q) / s_train.std()
    return alert, excess


def news_state(alert, excess):
    persist = (alert.rolling(PERSIST_W).sum() >= PERSIST_K).astype(float)
    persist[alert.rolling(PERSIST_W).count() < PERSIST_W] = np.nan
    gated = excess * persist                     # anomaly must persist to count
    span = LAG_FAR - LAG_NEAR + 1                # shift(30).rolling(61) = t-90..t-30
    past = gated.shift(LAG_NEAR).rolling(span)
    state = pd.DataFrame({
        "if_pressure_mean_30_90": past.mean(),
        "if_pressure_max_30_90": past.max(),
        "if_alert_share_30_90": persist.shift(LAG_NEAR).rolling(span).mean(),
        "if_alert_share_recent14": persist.rolling(RECENT).mean(),
    })
    state["if_recovery_signal"] = (state.if_pressure_mean_30_90
                                   * (1 - state.if_alert_share_recent14))
    return state[STATE_COLS], persist


def bounded(state):
    """Same state in fixed [0, 1] units, so a linear model cannot extrapolate far
    beyond what it has seen. Pressure x -> x / (1 + x); shares are already in [0, 1]."""
    b = pd.DataFrame(index=state.index)
    for c in ("if_pressure_mean_30_90", "if_pressure_max_30_90"):
        b[c] = state[c] / (1 + state[c])
    b["if_alert_share_30_90"] = state.if_alert_share_30_90
    b["if_alert_share_recent14"] = state.if_alert_share_recent14
    b["if_recovery_signal"] = b.if_pressure_mean_30_90 * (1 - b.if_alert_share_recent14)
    return b[STATE_COLS].add_suffix("_b")


def alert_episodes(persist, r1_ma7, level=2.0, merge_gap=14):
    """Group persistent-alert days into episodes and check what R1 did after."""
    on = persist[persist == 1].index
    eps = []
    for d in on:
        if eps and (d - eps[-1][1]).days <= merge_gap:
            eps[-1][1] = d
        else:
            eps.append([d, d])
    rows = []
    for s, e in eps:
        at_start = float(r1_ma7.loc[s])
        after = r1_ma7[(r1_ma7.index >= s + pd.Timedelta(days=LAG_NEAR))
                       & (r1_ma7.index <= s + pd.Timedelta(days=LAG_FAR))]
        rise = bool((after > level).any())
        first = r1_ma7[(r1_ma7.index >= s) & (r1_ma7 > level)]
        if at_start > level:
            kind = "R1 already high"
        elif rise:
            kind = "true alert"
        else:
            kind = "false alarm"
        rows.append({
            "start": s.date(), "end": e.date(), "days": (e - s).days + 1,
            "r1_ma7_at_start": round(at_start, 2),
            "r1_ma7_max_30_90d_after": round(float(after.max()), 2) if len(after) else None,
            f"r1_ma7_above_{level:g}_within_30_90d": rise,
            "lead_days": int((first.index[0] - s).days)
            if kind == "true alert" else None,
            "kind": kind,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- forecasting

def fit_predict(df, cols, train_end_origin, pred_index):
    """Standardize on the training window; bounded state columns pass through."""
    scaled = [c for c in cols if c not in BOUNDED_COLS]
    raw = [c for c in cols if c in BOUNDED_COLS]
    train = df.loc[:train_end_origin]
    scaler = StandardScaler().fit(train[scaled])

    def design(d):
        return np.hstack([scaler.transform(d[scaled]), d[raw].to_numpy()])

    model = SVR(**SVR_PARAMS).fit(design(train), train[TARGET])
    return model.predict(design(df.loc[pred_index]))


def walk_forward(df, cols, mode, eval_index):
    """Frozen: one fit before EVAL_START. Rolling: refit every REFIT_EVERY days.
    Training origins end HORIZON+1 days before each block, so every training
    label is observed before the first forecast in the block."""
    pred = pd.Series(np.nan, index=eval_index)
    starts = [eval_index[0]] if mode == "frozen" else eval_index[::REFIT_EVERY]
    fits = []
    for i, b in enumerate(starts):
        end = starts[i + 1] - pd.Timedelta(days=1) if i + 1 < len(starts) else eval_index[-1]
        block = eval_index[(eval_index >= b) & (eval_index <= end)]
        train_end = b - pd.Timedelta(days=HORIZON + 1)
        assert train_end + pd.Timedelta(days=HORIZON) < b
        pred.loc[block] = fit_predict(df, cols, train_end, block)
        fits.append({"block_start": b.date(), "block_end": block[-1].date(),
                     "train_end_origin": train_end.date(),
                     "n_train": int(len(df.loc[:train_end]))})
    assert pred.notna().all()
    return pred, fits


def period_table(y, preds):
    rows = []
    for p, (a, b) in PERIODS.items():
        m = (y.index >= a) & (y.index <= b)
        for name, pr in preds.items():
            rows.append({"period": p, "method": name, **metrics(y[m], pr[m])})
    return pd.DataFrame(rows)


def recognition(y, preds):
    """First origin from Oct 2023 at which the 7-day mean forecast of R1(t+7)
    reaches a level, versus the same rolling mean of the actual targets."""
    out = {}
    for level in RECOGNITION_LEVELS:
        actual = y.rolling(7).mean()[RECOGNITION_FROM:]
        ref = actual[actual >= level].index[0]
        row = {"actual": str(ref.date())}
        for name, pr in preds.items():
            r = pr.rolling(7).mean()[RECOGNITION_FROM:]
            hit = r[r >= level]
            row[name] = ({"date": str(hit.index[0].date()),
                          "days_vs_actual": int((hit.index[0] - ref).days)}
                         if len(hit) else None)
        out[f"level_{level:g}"] = row
    return out


def block_bootstrap(y, a, b, rng):
    """Paired circular block bootstrap of the RMSE improvement of a over b."""
    ea, eb = (y - a).to_numpy() ** 2, (y - b).to_numpy() ** 2
    n = len(ea)
    nb = int(np.ceil(n / BLOCK))
    gains = np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = (rng.integers(0, n, nb)[:, None] + np.arange(BLOCK)).ravel()[:n] % n
        gains[k] = 1 - np.sqrt(ea[idx].mean()) / np.sqrt(eb[idx].mean())
    point = 1 - np.sqrt(ea.mean()) / np.sqrt(eb.mean())
    return {"rmse_gain": float(point), "ci95": [float(np.quantile(gains, 0.025)),
                                                float(np.quantile(gains, 0.975))]}


def placebo_run(df, base, cols, shift, eval_index):
    """Same state values, wrong timing: circularly shift the state columns."""
    d = df.copy()
    d[cols] = np.roll(df[cols].to_numpy(), shift, axis=0)
    pred, _ = walk_forward(d, base + cols, "rolling", eval_index)
    return pred


# ---------------------------------------------------------------- main

def main():
    df = pd.read_parquet(RAW)
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    np.testing.assert_allclose(df.r1.shift(-HORIZON).iloc[:-HORIZON],
                               df[TARGET].iloc[:-HORIZON])
    assert df[NEWS_COLS].notna().all().all()

    base = V1_SVR["features"]

    df["r1_ma7"] = df.r1.rolling(7).mean()
    df["r1_ma28"] = df.r1.rolling(28).mean()

    print("Isolation Forest news state (monthly refits) ...", flush=True)
    alert, excess = if_scores(df[NEWS_COLS])
    state, persist = news_state(alert, excess)
    df = df.join(state).join(bounded(state))
    r1_ma7_full = df.r1_ma7.copy()

    # Causality check: rebuilding the state from news truncated at a cutoff
    # must reproduce the full-data state up to that cutoff.
    cut = pd.Timestamp("2023-11-15")
    a2, e2 = if_scores(df.loc[:cut, NEWS_COLS])
    s2, _ = news_state(a2, e2)
    prefix_ok = bool(np.allclose(s2.dropna().to_numpy(),
                                 state.loc[s2.dropna().index].to_numpy()))
    assert prefix_ok

    first_row = df[base + R1_HIST + STATE_COLS].dropna().index[0]
    df = df.loc[first_row:]
    eval_index = df.loc[EVAL_START:].index
    y = df.loc[eval_index, TARGET]
    print(f"rows from {first_row.date()}, eval {eval_index[0].date()} .. "
          f"{eval_index[-1].date()} ({len(eval_index)} origins)", flush=True)

    versions = {
        "frozen_svr": (base, "frozen"),
        "rolling_svr": (base, "rolling"),
        "frozen_svr_news": (base + STATE_COLS, "frozen"),
        "rolling_svr_news": (base + STATE_COLS, "rolling"),
        "rolling_svr_r1hist": (base + R1_HIST, "rolling"),
        "rolling_svr_r1hist_news": (base + R1_HIST + STATE_COLS, "rolling"),
        "frozen_svr_news_b": (base + BOUNDED_COLS, "frozen"),
        "rolling_svr_news_b": (base + BOUNDED_COLS, "rolling"),
        "rolling_svr_r1hist_news_b": (base + R1_HIST + BOUNDED_COLS, "rolling"),
    }
    preds, fit_log = {}, {}
    for name, (cols, mode) in versions.items():
        preds[name], fit_log[name] = walk_forward(df, cols, mode, eval_index)
        print(f"  {name:24s} RMSE all={root_mean_squared_error(y, preds[name]):.3f}",
              flush=True)
    preds["trailing7"] = df.loc[eval_index, "r1_ma7"]
    preds["persistence"] = df.loc[eval_index, "r1"]

    table = period_table(y, preds)

    # Placebo: same state, wrong timing.
    rng = np.random.default_rng(SEED)
    shifts = rng.integers(MIN_SHIFT, len(df) - MIN_SHIFT, N_PLACEBO)
    print(f"placebo: {N_PLACEBO} circular shifts x 2 variants ...", flush=True)
    pl_rows, placebo_summary = [], {}
    for variant, cols in (("rolling_svr_news", STATE_COLS),
                          ("rolling_svr_news_b", BOUNDED_COLS)):
        pl_preds = Parallel(n_jobs=-1)(delayed(placebo_run)(df, base, cols, int(s),
                                                             eval_index) for s in shifts)
        for s, pr in zip(shifts, pl_preds):
            row = {"variant": variant, "shift_days": int(s)}
            for p, (a, b) in PERIODS.items():
                m = (y.index >= a) & (y.index <= b)
                ref = root_mean_squared_error(y[m], preds["rolling_svr"][m])
                row[f"{p}_rmse_gain"] = 1 - root_mean_squared_error(y[m], pr[m]) / ref
            pl_rows.append(row)
        g_all = pd.DataFrame(pl_rows).query("variant == @variant")
        placebo_summary[variant] = {}
        for p, (a, b) in PERIODS.items():
            m = (y.index >= a) & (y.index <= b)
            actual = 1 - (root_mean_squared_error(y[m], preds[variant][m])
                          / root_mean_squared_error(y[m], preds["rolling_svr"][m]))
            g = g_all[f"{p}_rmse_gain"]
            placebo_summary[variant][p] = {
                "news_state_gain": float(actual),
                "placebo_median": float(g.median()),
                "placebo_p90": float(g.quantile(0.9)),
                "placebo_max": float(g.max()),
                "share_placebo_at_least_as_good": float((g >= actual).mean()),
            }
    placebo = pd.DataFrame(pl_rows)

    # Bootstrap: proposed vs its no-news twin, and vs the trailing baseline.
    boot = {}
    comparisons = [("rolling_svr_news", "rolling_svr"),
                   ("rolling_svr_news_b", "rolling_svr"),
                   ("rolling_svr_news_b", "trailing7"),
                   ("rolling_svr_r1hist_news_b", "rolling_svr_r1hist"),
                   ("rolling_svr_r1hist_news_b", "trailing7")]
    for p, (a, b) in PERIODS.items():
        m = (y.index >= a) & (y.index <= b)
        boot[p] = {f"{x}_vs_{r}": block_bootstrap(y[m], preds[x][m], preds[r][m], rng)
                   for x, r in comparisons}

    episodes = alert_episodes(persist[IF_START:].dropna(), r1_ma7_full)
    m = (y.index >= ONSET_WINDOW[0]) & (y.index <= ONSET_WINDOW[1])
    onset = {k: metrics(y[m], v[m]) for k, v in preds.items()}
    recog = recognition(y, {k: v for k, v in preds.items()})

    # Save
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "period_metrics.csv", index=False)
    pd.DataFrame(preds).assign(y_true=y).to_csv(OUT / "predictions.csv", index_label="date")
    episodes.to_csv(OUT / "alert_episodes.csv", index=False)
    placebo.to_csv(OUT / "placebo.csv", index=False)
    pd.concat([state, bounded(state), persist.rename("persistent_alert"),
               alert.rename("alert"), excess.rename("anomaly_excess")], axis=1).to_csv(
        OUT / "news_state.csv", index_label="date")
    (OUT / "metrics.json").write_text(json.dumps({
        "protocol": {
            "target": TARGET, "news_cols": NEWS_COLS, "state_cols": STATE_COLS,
            "if": {"start": str(IF_START.date()), "refit": "monthly, expanding",
                   "contamination": CONTAMINATION, "n_estimators": 200},
            "persistence": f">= {PERSIST_K} alert days in {PERSIST_W}",
            "state_window": f"t-{LAG_FAR} .. t-{LAG_NEAR}",
            "svr_params": SVR_PARAMS, "base_features": base, "r1_history": R1_HIST,
            "bounded_variant": "post hoc: pressure x/(1+x), shares unchanged, not "
                               "standardized; added after the pre-specified run "
                               "extrapolated to R1 forecasts of 10-25",
            "first_training_origin": str(first_row.date()),
            "eval": [str(eval_index[0].date()), str(eval_index[-1].date())],
            "refit_every_days": REFIT_EVERY, "purge_days": HORIZON,
            "placebo": {"n": N_PLACEBO, "min_shift_days": MIN_SHIFT, "seed": SEED},
            "bootstrap": {"n": N_BOOT, "block_days": BLOCK},
            "periods": PERIODS, "onset_window": ONSET_WINDOW,
        },
        "periods": {p: table[table.period == p].set_index("method")
                    .drop(columns="period").to_dict(orient="index") for p in PERIODS},
        "onset_window": onset,
        "recognition": recog,
        "placebo": placebo_summary,
        "bootstrap": boot,
        "alert_summary": episodes.kind.value_counts().to_dict(),
        "fits": {k: len(v) for k, v in fit_log.items()},
        "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn")},
    }, indent=2, default=str))
    (OUT / "validation.json").write_text(json.dumps({
        "daily_contiguous": True, "target_alignment": True,
        "state_prefix_invariance_cutoff": str(cut.date()),
        "state_prefix_invariance": prefix_ok,
        "purge_asserted_every_fit": True,
        "rolling_fit_log": fit_log["rolling_svr_news"],
    }, indent=2, default=str))

    plot_alerts(r1_ma7_full, state, episodes)
    plot_crisis(y, preds, episodes)
    plot_placebo(placebo.query("variant == 'rolling_svr_news_b'"),
                 placebo_summary["rolling_svr_news_b"])

    print("\nRMSE by period")
    print(table.pivot(index="method", columns="period", values="RMSE")
          .loc[list(LABELS), list(PERIODS)].round(3).to_string())
    print("\nmean prediction by period")
    print(table.pivot(index="method", columns="period", values="pred_mean")
          .loc[list(LABELS), list(PERIODS)].round(2).to_string())
    print("\nalert episodes\n", episodes.to_string(index=False))
    print("\nrecognition", json.dumps(recog, indent=1))
    print("\nplacebo (share of shifted states at least as good)")
    print(pd.DataFrame({v: {p: d["share_placebo_at_least_as_good"] for p, d in s.items()}
                        for v, s in placebo_summary.items()}).round(2).to_string())
    print("\nbootstrap RMSE gain [95% CI]")
    for p, d in boot.items():
        for k, v in d.items():
            print(f"  {p:12s} {k:48s} {v['rmse_gain']:+.3f} "
                  f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")


# ---------------------------------------------------------------- figures

def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=RULE, linewidth=0.5, alpha=0.6)


def shade(ax, episodes, label=True):
    for i, r in enumerate(episodes.itertuples()):
        ax.axvspan(pd.Timestamp(r.start), pd.Timestamp(r.end) + pd.Timedelta(days=1),
                   color=ORANGE, alpha=0.18, linewidth=0, zorder=0,
                   label="persistent news alert" if (label and i == 0) else None)


def plot_alerts(r1_ma7, state, episodes):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
    d = r1_ma7.loc[IF_START:]
    shade(ax1, episodes)
    ax1.plot(d.index, d, color=INK, linewidth=1.2, label="R1, 7-day mean")
    for r in episodes.itertuples():
        if r.kind == "true alert":
            s = pd.Timestamp(r.start)
            ax1.annotate(f"alert starts {s:%d %b %Y}\nR1 above 2 after {int(r.lead_days)} days",
                         (s, 0.3), xytext=(-150, 60), textcoords="offset points",
                         fontsize=8, color=INK,
                         arrowprops={"arrowstyle": "-", "color": INK_2})
    ax1.set_ylabel("R1 (0-10)", color=INK_2)
    ax1.set_ylim(0, 6.5)
    n_false = int((episodes.kind == "false alarm").sum())
    ax1.set_title(f"News alerts vs R1: 1 alert before the crisis, {n_false} false alarms "
                  "(no R1 rise 30-90 days later)",
                  loc="left", fontsize=11, color=INK)
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax1)
    shade(ax2, episodes, label=False)
    ax2.plot(d.index, state.loc[d.index, "if_pressure_mean_30_90"], color=BLUE,
             linewidth=1.5)
    ax2.set_ylabel("news pressure\n(t-90 .. t-30)", color=INK_2)
    style(ax2)
    fig.tight_layout()
    fig.savefig(OUT / "alert_timeline.png", dpi=150)
    plt.close(fig)


def plot_crisis(y, preds, episodes):
    a, b = "2023-09-01", "2025-02-28"
    yy = y[a:b]
    eps = episodes[(pd.to_datetime(episodes.end) >= a)
                   & (pd.to_datetime(episodes.start) <= b)]
    panels = [
        ("Pre-specified: standardized news state extrapolates",
         (("rolling_svr", BLUE), ("rolling_svr_news", ORANGE)), None),
        ("Post-hoc: bounded news state",
         (("rolling_svr", BLUE), ("rolling_svr_news_b", ORANGE),
          ("rolling_svr_r1hist_news_b", AQUA)), (-1, 10)),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.4), sharex=True,
                             gridspec_kw={"hspace": 0.18})
    for ax, (title, series, ylim) in zip(axes, panels):
        shade(ax, eps)
        ax.plot(yy.index, yy, color=INK, linewidth=1, alpha=0.75, label="actual R1 (t+7)")
        ax.plot(yy.index, preds["trailing7"][a:b], color=MUTED, linewidth=1.5,
                linestyle="--", label=LABELS["trailing7"])
        for name, color in series:
            ax.plot(yy.index, preds[name][a:b], color=color, linewidth=2,
                    label=LABELS[name])
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_ylabel("R1 (0-10)", color=INK_2)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncols=2)
        style(ax)
    fig.suptitle("Walk-forward forecasts through the crisis (monthly refits, R1 at t+7)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "crisis_forecasts.png", dpi=150)
    plt.close(fig)


def plot_placebo(placebo, summary):
    panels = [("2023_onset", "2023 (onset)"), ("high_crisis", "Jan-Jul 2024 (high crisis)"),
              ("all", "2023-2026 (all)")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (p, title) in zip(axes, panels):
        g = placebo[f"{p}_rmse_gain"] * 100
        ax.hist(g, bins=15, color=RULE, edgecolor="white", linewidth=1,
                label="placebo (shifted news state)")
        v = summary[p]["news_state_gain"] * 100
        ax.axvline(v, color=ORANGE, linewidth=2.5, label="real bounded news state")
        ax.axvline(0, color=INK_2, linewidth=0.8, linestyle=":")
        ax.set_title(f"{title}\n{summary[p]['share_placebo_at_least_as_good']:.0%} of "
                     "placebos at least as good", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("RMSE gain over rolling SVR (%)", color=INK_2, fontsize=9)
        style(ax)
    axes[0].set_ylabel("placebo draws", color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="lower center", ncols=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "placebo_gain.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
