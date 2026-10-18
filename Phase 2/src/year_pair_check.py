"""Year-pair check: train on one calendar year, validate on the next.

Run from the repository root:
    .venv/bin/python 'Phase 2/src/year_pair_check.py'

Question: is the v1 failure specific to the 2024 Red Sea crisis? If models
trained on one year forecast the next year well in calm periods but break on
the pairs that touch 2024, the crisis is the problem. If they also fail on
calm pairs, short-horizon R1 is unpredictable outside the crisis.

Exploratory diagnostic. The v1 features and tuned hyperparameters are reused
unchanged; nothing is retuned per pair.
"""
from importlib.metadata import version
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


P2 = Path(__file__).resolve().parents[1]
RAW = P2.parent / "Phase 1" / "data" / "processed" / "model_ready.parquet"
OUT = P2 / "results" / "year_pair_check"
TARGET = "target_r1_t7"
HORIZON = 7

# (train years, validation year). Consecutive pairs, plus 2021 -> 2023.
PAIRS = [(2019, 2020), (2020, 2021), (2021, 2022), (2021, 2023), (2022, 2023),
         (2023, 2024), (2024, 2025), (2025, 2026)]
CRISIS_YEARS = {2024}

# Light-mode chart tokens (reference palette).
INK, INK_2, MUTED, RULE = "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
BLUE, RED, ORANGE, NEUTRAL = "#2a78d6", "#d03b3b", "#eb6834", "#f0efec"


def metrics(y, pred):
    return {
        "R2": float(r2_score(y, pred)),
        "RMSE": float(root_mean_squared_error(y, pred)),
        "MAE": float(mean_absolute_error(y, pred)),
        "pred_mean": float(np.mean(pred)),
    }


def make_models(v1):
    """The four v1 models with their saved hyperparameters."""
    return {
        "ridge": (Ridge(**v1["ridge"]["best_params"]), "trim"),
        "svr": (SVR(**v1["svr"]["best_params"]), "trim"),
        "rf": (RandomForestRegressor(**v1["rf"]["best_params"], random_state=42,
                                     n_jobs=-1), "full"),
        "xgboost": (XGBRegressor(**v1["xgboost"]["best_params"], tree_method="hist",
                                 objective="reg:squarederror", random_state=42,
                                 n_jobs=-1), "full"),
    }


def run_pair(df, feats, v1, train_mask, val_mask):
    """Fit every model on train rows, score models and baselines on val rows."""
    y_tr, y_va = df.loc[train_mask, TARGET], df.loc[val_mask, TARGET]
    preds = {
        "train_mean": np.full(len(y_va), y_tr.mean()),
        "persistence": df.loc[val_mask, "r1"].to_numpy(),
        "ma28": df.loc[val_mask, "ma28"].to_numpy(),
    }
    for name, (model, fset) in make_models(v1).items():
        cols = feats[fset]
        # Scaler sees training rows only, so no validation-year statistics leak in.
        scaler = StandardScaler().fit(df.loc[train_mask, cols])
        model.fit(scaler.transform(df.loc[train_mask, cols]), y_tr)
        preds[name] = model.predict(scaler.transform(df.loc[val_mask, cols]))
    return {k: metrics(y_va, p) for k, p in preds.items()}, preds


def main():
    df = pd.read_parquet(RAW)
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    np.testing.assert_allclose(df.r1.shift(-HORIZON).iloc[:-HORIZON],
                               df[TARGET].iloc[:-HORIZON])
    df["ma28"] = df.r1.rolling(28, min_periods=28).mean()

    v1 = {m: json.loads((P2 / "results" / f"{m}_metrics.json").read_text())
          for m in ("ridge", "svr", "rf", "xgboost")}
    feats = {"trim": v1["ridge"]["features"], "full": v1["rf"]["features"]}
    assert v1["svr"]["features"] == feats["trim"]
    assert v1["xgboost"]["features"] == feats["full"]
    assert df[feats["full"] + feats["trim"]].notna().all().all()

    year = df.index.year
    label_date = df.index + pd.Timedelta(days=HORIZON)
    rows, all_preds, meta = [], [], []
    for window in ("one_year", "expanding"):
        for tr_year, va_year in PAIRS:
            if window == "expanding" and va_year != tr_year + 1:
                continue  # the 2021 -> 2023 gap pair only makes sense as one year
            first = tr_year if window == "one_year" else year.min()
            # Purge: drop train origins whose t+7 label falls after the train year.
            train = (year >= first) & (year <= tr_year) & (label_date.year <= tr_year)
            val = year == va_year
            assert df.loc[val, "ma28"].notna().all()
            scores, preds = run_pair(df, feats, v1, train, val)
            y_va = df.loc[val, TARGET]
            info = {
                "window": window, "pair": f"{tr_year}->{va_year}",
                "train_start": str(df.index[train][0].date()),
                "train_end": str(df.index[train][-1].date()),
                "n_train": int(train.sum()), "n_val": int(val.sum()),
                "train_target_mean": float(df.loc[train, TARGET].mean()),
                "val_target_mean": float(y_va.mean()),
                "val_target_std": float(y_va.std()),
                "val_r1_lag7_autocorr": float(df.loc[val, "r1"].autocorr(HORIZON)),
                "touches_crisis": bool({tr_year, va_year} & CRISIS_YEARS),
            }
            meta.append(info)
            for name, s in scores.items():
                rows.append({"window": window, "pair": info["pair"], "method": name, **s})
            p = pd.DataFrame(preds, index=y_va.index).assign(
                y_true=y_va, window=window, pair=info["pair"])
            all_preds.append(p)
            best = max((k for k in scores if k not in ("train_mean", "persistence", "ma28")),
                       key=lambda k: scores[k]["R2"])
            print(f"{window:9s} {info['pair']}  n={info['n_train']:4d}/{info['n_val']}  "
                  f"best model {best:7s} R2={scores[best]['R2']:+.2f}  "
                  f"ma28 R2={scores['ma28']['R2']:+.2f}  "
                  f"val lag7 ac={info['val_r1_lag7_autocorr']:+.2f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "pair_scores.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / "pair_info.csv", index=False)
    pd.concat(all_preds).to_csv(OUT / "predictions.csv", index_label="date")

    timeline = crisis_timeline(df)
    (OUT / "summary.json").write_text(json.dumps({
        "target": TARGET, "pairs": [f"{a}->{b}" for a, b in PAIRS],
        "notes": [
            "v1 features and saved hyperparameters reused; no per-pair tuning.",
            "StandardScaler fitted on each training window only.",
            "Train origins whose t+7 label lands after the train year are dropped.",
            "R2 is computed against the validation year's own mean, so it measures "
            "skill at tracking within-year movement, not just the level.",
            "2019 starts 2019-06-29 (R1 warm-up); 2026 ends 2026-09-06.",
        ],
        "crisis_timeline": timeline,
        "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost")},
    }, indent=2))
    plot_timeline(df, timeline)
    plot_heatmaps(res)
    print("\n", res.pivot_table(index=["window", "pair"], columns="method",
                                values="R2", sort=False).round(2).to_string())


def crisis_timeline(df):
    r1 = df.r1
    ma7 = r1.rolling(7).mean()
    ma28 = df.ma28
    pre = r1[:"2023-11-30"]
    after_nov23 = ma7["2023-11-01":]
    return {
        "pre_crisis_r1_mean": float(pre.mean()),
        "pre_crisis_r1_std": float(pre.std()),
        "first_ma7_above_2": str(after_nov23[after_nov23 > 2].index[0].date()),
        "first_ma7_above_3": str(after_nov23[after_nov23 > 3].index[0].date()),
        "last_ma7_above_3": str(after_nov23[after_nov23 > 3].index[-1].date()),
        "daily_peak_date": str(r1.idxmax().date()), "daily_peak": float(r1.max()),
        "ma28_peak_date": str(ma28.idxmax().date()), "ma28_peak": float(ma28.max()),
        "yearly": {int(y): {"mean": float(g.mean()), "std": float(g.std()),
                            "lag7_autocorr": float(g.autocorr(7)),
                            "bem_daily_transits": float(df.loc[g.index, "bem_n_total"].mean())}
                   for y, g in r1.groupby(r1.index.year)},
    }


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=RULE, linewidth=0.5, alpha=0.6)


def plot_timeline(df, t):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axvspan(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"),
               color=NEUTRAL, zorder=0)
    ax.plot(df.index, df.r1, color=MUTED, linewidth=0.6, label="R1 (daily)")
    ax.plot(df.index, df.ma28, color=BLUE, linewidth=2, label="R1, 28-day mean")
    events = [("2021-03-23", "Ever Given"), ("2023-11-19", "Galaxy Leader"),
              ("2023-12-15", "Maersk pause")]
    for i, (d, name) in enumerate(events):
        ax.axvline(pd.Timestamp(d), color=INK_2, linewidth=0.8, linestyle=":")
        ax.text(pd.Timestamp(d), 7.3 - 0.55 * (i % 2), f" {name}", fontsize=8,
                color=INK_2, va="top")
    peak = pd.Timestamp(t["ma28_peak_date"])
    ax.annotate(f"28-day peak {t['ma28_peak']:.1f}\n{peak:%d %b %Y}",
                (peak, t["ma28_peak"]), xytext=(25, 5), textcoords="offset points",
                fontsize=8, color=INK, arrowprops={"arrowstyle": "-", "color": INK_2})
    ax.text(pd.Timestamp("2024-07-01"), 0.15, "2024", ha="center", fontsize=9, color=INK_2)
    ax.set_ylim(0, 7.5)
    ax.set_ylabel("R1 (0-10)", color=INK_2)
    ax.set_title("R1 over time: one sustained spike, Dec 2023 to autumn 2024",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.88))
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "r1_timeline.png", dpi=150)
    plt.close(fig)


def plot_heatmaps(res):
    order = ["train_mean", "persistence", "ma28", "ridge", "svr", "rf", "xgboost"]
    labels = ["Train mean", "Persistence", "28-day mean", "Ridge", "SVR", "RF", "XGBoost"]
    cmap = LinearSegmentedColormap.from_list("div", [RED, NEUTRAL, BLUE])
    windows = [("one_year", "Train on one year only"),
               ("expanding", "Train on all earlier years")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"wspace": 0.35})
    for ax, (w, title) in zip(axes, windows):
        grid = (res[res.window == w].pivot_table(index="pair", columns="method",
                                                   values="R2", sort=False)[order])
        ax.imshow(grid.clip(-1, 1).to_numpy(), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(grid.to_numpy()):
            ax.text(j, i, f"{v:.2f}" if v > -10 else f"{v:.0f}", ha="center",
                    va="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(order)), labels, rotation=30, ha="right")
        ax.set_yticks(range(len(grid)), [p.replace("->", " → ") for p in grid.index])
        for i, p in enumerate(grid.index):
            if "2024" in p:
                ax.get_yticklabels()[i].set_fontweight("bold")
        ax.axvline(2.5, color=INK, linewidth=1)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.tick_params(colors=INK_2, labelsize=9, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Validation R² by year pair (R1 at t+7; colors clipped to ±1; "
                 "bold = pair touches 2024)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.86)
    fig.savefig(OUT / "r2_by_pair.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
