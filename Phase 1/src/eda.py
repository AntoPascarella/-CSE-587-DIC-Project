"""The ten EDA operations, E1-E10.

Each function writes at least one figure to Report/figures/E<nn>_*.png, a
supporting table to results/tables/, and its headline numbers to the shared
Metrics store, so every sentence in the report can cite a measured value.

Train/test in this module means calendar split of the merged frame
(<= 2024-12-31 vs >= 2025-01-01), before warm-up and target trimming.
"""
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf, adfuller, pacf

from . import config, risk_index
from .utils import (CP_COLORS, INK_2, MUTED, Metrics, diverging_cmap, get_logger, save_fig,
                    save_table, sequential_cmap, shade_events)

log = get_logger()

CPS = list(config.CHOKEPOINTS.values())
NAMES = config.CHOKEPOINT_NAMES
NEWS_MAIN = ["news_events", "news_conflict_score", "news_material_conflict", "news_assault",
             "news_tone_mean", "news_goldstein_mean", "news_geo_yem", "news_sources",
             "news_maritime_conflict", "news_yemen_abroad_conflict"]
# E8 headline series, fixed before looking at results: the Goldstein-weighted
# conflict score of events located on the corridor's waterways.
E8_HEADLINE = "news_maritime_conflict"


def _is_train(idx) -> np.ndarray:
    return np.asarray(idx <= config.TRAIN_END)


def _stats(s: pd.Series) -> dict:
    s = s.astype("float64").dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    return {"n": len(s), "mean": s.mean(), "median": s.median(), "std": s.std(),
            "iqr": q3 - q1, "skew": s.skew(), "kurtosis": s.kurt()}


def _fences(s: pd.Series):
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def _year_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


# ------------------------------------------------------------------ E1
def e1_summary(merged: pd.DataFrame, m: Metrics):
    """E1. Descriptive statistics per chokepoint (pooling three levels manufactures skew)."""
    cols = ["n_total", "n_container", "n_dry_bulk", "n_general_cargo", "n_roro", "n_tanker", "capacity"]
    rows = [{"group": cp, "feature": c, **_stats(merged[f"{cp}_{c}"])} for cp in CPS for c in cols]
    pooled = pd.concat([merged[f"{cp}_n_total"] for cp in CPS])
    rows.append({"group": "pooled", "feature": "n_total", **_stats(pooled)})
    rows += [{"group": "news", "feature": c, **_stats(merged[c])} for c in NEWS_MAIN]
    table = pd.DataFrame(rows)
    save_table(table, "E01_summary_statistics", index=False)

    train = merged.loc[_is_train(merged.index)]
    train_skew = {cp: train[f"{cp}_n_total"].skew() for cp in CPS}
    m.log("E1", train_skew_n_total=train_skew, pooled_skew_n_total=pooled.skew(),
          per_chokepoint_mean_n_total={cp: merged[f"{cp}_n_total"].mean() for cp in CPS})

    # Figure: the headline rows rendered as a table
    show = table[(table["feature"].isin(["n_total", "capacity"]) & table["group"].isin(CPS + ["pooled"]))
                 | (table["group"] == "news") & table["feature"].isin(NEWS_MAIN[:4] + ["news_tone_mean"])]
    label = lambda r: (f"{NAMES.get(r.group, r.group)} - {r.feature}" if r.group in CPS
                       else f"{r.group} - {r.feature}")
    fmt = lambda v: f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}"
    cells = [[fmt(r[c]) for c in ["mean", "median", "std", "iqr", "skew", "kurtosis"]] for _, r in show.iterrows()]
    fig, ax = plt.subplots(figsize=(10, 0.3 * len(show) + 0.4))
    ax.axis("off")
    tb = ax.table(cellText=cells, rowLabels=[label(r) for r in show.itertuples()],
                  colLabels=["mean", "median", "std", "IQR", "skew", "kurtosis"], loc="center", cellLoc="right")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.25)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#e1e0d9")
        if r == 0:
            cell.set_text_props(weight="bold", color=INK_2)
    fig.suptitle("E1  Summary statistics per chokepoint and news feature, 2019-01-01 to 2026-09-13",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    save_fig(fig, "E01_summary_statistics")


# ------------------------------------------------------------------ E2
def _dist_panel(ax_h, ax_b, s: pd.Series, train, color, title, log_scale=False, unit="value"):
    """Histogram + KDE (train vs test) and box plots against TRAIN-period Tukey fences."""
    s = s.astype("float64")
    tr, te = s[train], s[~train]
    lo, hi = _fences(tr)
    x = np.log1p(s) if log_scale else s
    xtr, xte = x[train], x[~train]
    bins = np.histogram_bin_edges(x, bins=50)
    ax_h.hist(xtr, bins=bins, density=True, color=MUTED, alpha=0.3, lw=0)
    ax_h.hist(xte, bins=bins, density=True, color=color, alpha=0.3, lw=0)
    grid = np.linspace(x.min(), x.max(), 300)
    for part, c, name in [(xtr, MUTED, f"train (n={len(tr)})"), (xte, color, f"test (n={len(te)})")]:
        if part.nunique() > 1:
            ax_h.plot(grid, stats.gaussian_kde(part)(grid), color=c, lw=1.6, label=name)
    for f in (lo, hi):
        fx = np.log1p(max(f, 0)) if log_scale else f
        ax_h.axvline(fx, color=INK_2, ls="--", lw=0.8)
    ax_h.set_title(title)
    ax_h.legend(loc="upper right")
    ax_h.set_xlabel(f"log(1 + {unit})" if log_scale else unit)

    bp = ax_b.boxplot([xtr, xte], tick_labels=["train", "test"], widths=0.5, patch_artist=True,
                      medianprops={"color": "white", "lw": 1.5}, flierprops={"ms": 2, "alpha": 0.4})
    for patch, c in zip(bp["boxes"], [MUTED, color]):
        patch.set(facecolor=c, edgecolor=c)
    for f in (lo, hi):
        fx = np.log1p(max(f, 0)) if log_scale else f
        ax_b.axhline(fx, color=INK_2, ls="--", lw=0.8)
    out_tr = int(((tr < lo) | (tr > hi)).sum())
    out_te = int(((te < lo) | (te > hi)).sum())
    ax_b.set_title(f"outside train fences: {out_tr} train, {out_te} test", fontsize=8, fontweight="normal")
    return {"fence_low": lo, "fence_high": hi, "outside_train": out_tr, "outside_test": out_te,
            "n_train": len(tr), "n_test": len(te)}


def e2_distributions(merged: pd.DataFrame, m: Metrics):
    """E2. Distributions with train vs test KDE and Tukey 1.5xIQR fences from the train period."""
    train = _is_train(merged.index)
    res = {}
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), gridspec_kw={"width_ratios": [2.3, 1]})
    for i, cp in enumerate(CPS):
        res[cp] = _dist_panel(axes[i, 0], axes[i, 1], merged[f"{cp}_n_total"], train, CP_COLORS[cp],
                              f"{NAMES[cp]}: daily transits (dashed = train Tukey fences)",
                              unit="vessel transits / day")
    fig.suptitle("E2  Transit distributions shift between train and test", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "E02_distributions_transits")

    news = ["news_events", "news_conflict_score"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), gridspec_kw={"width_ratios": [2.3, 1]})
    for i, c in enumerate(news):
        res[c] = _dist_panel(axes[i, 0], axes[i, 1], merged[c], train, INK_2,
                             f"{c} (log scale, dashed = train fences)", log_scale=True)
    fig.suptitle("E2  News feature distributions, train vs test", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "E02_distributions_news")

    save_table(pd.DataFrame(res).T, "E02_tukey_outliers")
    m.log("E2", tukey=res)


# ------------------------------------------------------------------ E3
def e3_timeseries(merged: pd.DataFrame, m: Metrics):
    """E3. Multi-year overlay: transits (top) and conflict events (bottom) on a shared time axis.

    Two stacked panels instead of a dual y-axis: two scales on one plot invite
    reading a crossing point that is an artefact of the axis limits.
    """
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                 gridspec_kw={"height_ratios": [1.7, 1]})
    for cp in CPS:
        s = merged[f"{cp}_n_total"].astype("float64")
        a1.plot(s.index, s, color=CP_COLORS[cp], lw=0.4, alpha=0.25)
        ma = s.rolling(config.SHORT_WINDOW).mean()
        a1.plot(ma.index, ma, color=CP_COLORS[cp], lw=1.4, label=NAMES[cp])
        a1.annotate(NAMES[cp], (ma.index[-1], ma.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    color=INK_2, fontsize=7, va="center")
    a1.set_ylabel("vessel transits / day")
    a1.legend(loc="upper left", ncol=3)
    shade_events(a1)
    a1.set_title("E3  Daily transits (7-day mean, raw faint) and corridor news events", pad=14)

    for col, color, name in [("news_maritime_events", INK_2, "on corridor waterways"),
                             ("news_yemen_abroad_events", "#4a3aa7", "Yemeni actors outside Yemen")]:
        n = merged[col].astype("float64")
        a2.plot(n.index, n, color=color, lw=0.4, alpha=0.25)
        a2.plot(n.index, n.rolling(config.SHORT_WINDOW).mean(), color=color, lw=1.3, label=name)
    a2.set_ylabel("news events / day")
    a2.legend(loc="upper left", ncol=2)
    shade_events(a2, label=False)
    _year_axis(a2)
    fig.tight_layout()
    save_fig(fig, "E03_timeseries_overlay")

    yearly = merged[[f"{cp}_n_total" for cp in CPS] + ["news_events", "news_material_conflict",
                                                     "news_maritime_events", "news_yemen_abroad_events"]] \
        .groupby(merged.index.year).mean()
    save_table(yearly, "E03_yearly_means")
    m.log("E3", yearly_means=yearly.round(2).to_dict())


# ------------------------------------------------------------------ E4
def e4_seasonality(merged: pd.DataFrame, m: Metrics):
    """E4. MSTL decomposition (weekly + annual) and the measured day-of-week spread."""
    out, fits = {}, {}
    for cp in CPS:
        s = merged[f"{cp}_n_total"].astype("float64")
        res = MSTL(s, periods=(7, 365)).fit()
        fits[cp] = res
        dow = s.groupby(s.index.dayofweek).mean()
        weekly = res.seasonal["seasonal_7"]
        short = s - res.trend - res.seasonal["seasonal_365"]      # what a 7-day window acts on
        # MSTL lets the seasonal shapes drift, so average each component over its
        # cycle position before measuring amplitude; raw max-min would count noise.
        weekly_prof = weekly.groupby(weekly.index.dayofweek).mean()
        annual = res.seasonal["seasonal_365"]
        annual_prof = annual.groupby(annual.index.dayofyear).mean()
        out[cp] = {
            "dow_spread_pct_of_mean": 100 * (dow.max() - dow.min()) / s.mean(),
            "weekly_component_spread_pct_of_mean": 100 * (weekly_prof.max() - weekly_prof.min()) / s.mean(),
            "weekly_share_of_short_term_variance": weekly.var() / short.var(),
            "annual_component_spread_pct_of_mean": 100 * (annual_prof.max() - annual_prof.min()) / s.mean(),
            "resid_std": res.resid.std(),
            "daily_std_around_ma7": (s - s.rolling(7).mean()).std(),
            "mean": s.mean(),
        }

    res = fits["bem"]
    fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    parts = [("observed", res.observed), ("trend", res.trend),
             ("weekly (7)", res.seasonal["seasonal_7"]), ("annual (365)", res.seasonal["seasonal_365"]),
             ("residual", res.resid)]
    for ax, (name, series) in zip(axes, parts):
        ax.plot(series.index, series, color=CP_COLORS["bem"], lw=0.6 if name != "trend" else 1.4)
        ax.set_ylabel(name)
    _year_axis(axes[-1])
    axes[0].set_title("E4  MSTL decomposition of Bab el-Mandeb daily transits")
    fig.tight_layout()
    save_fig(fig, "E04_mstl_bem")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    width = 0.26
    for i, cp in enumerate(CPS):
        s = merged[f"{cp}_n_total"].astype("float64")
        prof = 100 * (s.groupby(s.index.dayofweek).mean() / s.mean() - 1)
        ax.bar(np.arange(7) + (i - 1) * width, prof, width=width - 0.02, color=CP_COLORS[cp],
               label=f"{NAMES[cp]} (spread {out[cp]['dow_spread_pct_of_mean']:.1f}%)")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(7), days)
    ax.set_ylabel("% deviation from mean")
    ax.legend(loc="lower left")
    ax.set_title("E4  Day-of-week profile of transits")
    save_fig(fig, "E04_day_of_week")

    save_table(pd.DataFrame(out).T, "E04_seasonality")
    m.log("E4", seasonality=out)


# ------------------------------------------------------------------ E5
def _adf(s: pd.Series) -> tuple[float, float]:
    s = s.dropna().astype("float64")
    with warnings.catch_warnings():                  # statsmodels return-type deprecation notice
        warnings.simplefilter("ignore", FutureWarning)
        stat, p, *_ = adfuller(s, autolag="AIC")
    return stat, p


def e5_stationarity(merged: pd.DataFrame, r1: pd.Series, m: Metrics):
    """E5. Augmented Dickey-Fuller on levels, first differences, and the pre-crisis sub-sample."""
    series = {f"{cp}_n_total": merged[f"{cp}_n_total"] for cp in CPS}
    series.update({c: merged[c] for c in ["news_events", "news_conflict_score", "news_material_conflict"]})
    series["r1"] = r1
    rows = []
    for name, s in series.items():
        s = s.astype("float64")
        st, p = _adf(s)
        st_d, p_d = _adf(s.diff())
        _, p_pre = _adf(s.loc[:"2022-12-31"])
        rows.append({"series": name, "adf_stat_level": st, "p_level": p, "adf_stat_diff": st_d,
                     "p_diff": p_d, "p_level_2019_2022": p_pre})
    table = pd.DataFrame(rows).set_index("series")
    save_table(table, "E05_adf")

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for ax, (name, color) in zip(axes, [("bem_n_total", CP_COLORS["bem"]), ("news_material_conflict", INK_2),
                                        ("r1", CP_COLORS["bem"])]):
        s = series[name].astype("float64")
        mu, sd = s.rolling(90).mean(), s.rolling(90).std()
        ax.plot(s.index, s, color=color, lw=0.4, alpha=0.35)
        ax.plot(mu.index, mu, color=color, lw=1.4, label="90-day mean")
        ax.fill_between(mu.index, mu - sd, mu + sd, color=color, alpha=0.12, lw=0, label="+/- 1 sd")
        r = table.loc[name]
        ax.set_title(f"{name}:  ADF p = {r.p_level:.3f} (level), {r.p_diff:.1e} (diff), "
                     f"{r.p_level_2019_2022:.3f} (level, 2019-2022)", fontsize=9)
        ax.legend(loc="upper left")
    _year_axis(axes[-1])
    fig.suptitle("E5  Rolling mean and spread with ADF p-values", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "E05_stationarity")
    m.log("E5", adf=table.round(4).to_dict(orient="index"))


# ------------------------------------------------------------------ E6
def e6_autocorrelation(r1: pd.Series, m: Metrics):
    """E6. ACF and PACF of R1 to 30 lags."""
    s = r1.dropna()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    plot_acf(s, lags=config.MAX_LAG, ax=a1, color=CP_COLORS["bem"], vlines_kwargs={"colors": CP_COLORS["bem"]})
    plot_pacf(s, lags=config.MAX_LAG, ax=a2, method="ywm", color=CP_COLORS["bem"],
              vlines_kwargs={"colors": CP_COLORS["bem"]})
    a1.set_title("E6  ACF of R1")
    a2.set_title("PACF of R1")
    for ax in (a1, a2):
        ax.set_xlabel("lag (days)")
    fig.tight_layout()
    save_fig(fig, "E06_acf_pacf_r1")

    band = 1.96 / np.sqrt(len(s))
    a = acf(s, nlags=config.MAX_LAG)
    p = pacf(s, nlags=config.MAX_LAG, method="ywm")
    save_table(pd.DataFrame({"acf": a, "pacf": p}).rename_axis("lag"), "E06_acf_pacf")
    m.log("E6", n=len(s), band=band, acf_lag1=a[1], acf_lag7=a[7], acf_lag30=a[30],
          significant_pacf_lags=[int(k) for k in range(1, len(p)) if abs(p[k]) > band])


# ------------------------------------------------------------------ E7
def e7_correlation(merged: pd.DataFrame, r1: pd.Series, pw_raw: pd.DataFrame, m: Metrics):
    """E7. Pearson and Spearman heatmaps; confirms the C8 drops were exact redundancies."""
    cols = [f"{cp}_{c}" for cp in CPS for c in ["n_total", "n_container", "n_dry_bulk", "n_tanker", "capacity"]]
    cols += NEWS_MAIN
    df = merged[cols].astype("float64").assign(r1=r1)
    pear, spear = df.corr(), df.corr(method="spearman")
    save_table(pear, "E07_pearson")
    save_table(spear, "E07_spearman")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), layout="constrained")
    for ax, mat, name in [(axes[0], pear, "Pearson"), (axes[1], spear, "Spearman")]:
        im = ax.imshow(mat, cmap=diverging_cmap(), vmin=-1, vmax=1)
        ax.set_xticks(range(len(mat)), mat.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(mat)), mat.index if ax is axes[0] else [], fontsize=7)
        ax.grid(False)
        ax.set_title(f"{name} correlation")
    fig.colorbar(im, ax=axes, shrink=0.7, label="correlation")
    fig.suptitle("E7  Feature correlations (transits, news, R1)", x=0.01, ha="left", fontweight="bold")
    save_fig(fig, "E07_correlation_heatmaps")

    upper = pear.where(np.triu(np.ones(pear.shape, dtype=bool), k=1)).stack()
    collinear = upper[upper.abs() >= 0.9].sort_values(key=abs, ascending=False)
    save_table(collinear.rename("pearson").to_frame(), "E07_collinear_pairs")

    # C8 check on the raw source: the dropped aggregates are exact sums of their parts.
    n4 = pw_raw[[f"n_{t}" for t in config.CARGO_TYPES]].sum(axis=1)
    c4 = pw_raw[[f"capacity_{t}" for t in config.CARGO_TYPES]].sum(axis=1)
    m.log("E7", n_pairs_abs_r_ge_0_9=len(collinear),
          top_collinear={f"{a} ~ {b}": v for (a, b), v in collinear.head(10).items()},
          c8_corr_n_cargo_vs_components=np.corrcoef(pw_raw["n_cargo"], n4)[0, 1],
          c8_corr_capacity_cargo_vs_components=np.corrcoef(pw_raw["capacity_cargo"], c4)[0, 1],
          r1_vs_news_spearman={c: spear.at["r1", c] for c in NEWS_MAIN})


# ------------------------------------------------------------------ E8
def _ccf(x: pd.Series, y: pd.Series, max_lag: int, window=None) -> pd.DataFrame:
    """corr(x_{t-k}, y_t) for k = 0..max_lag. Lags are taken on the full series, then
    restricted to the window, so early window days use news from before the window."""
    rows = []
    for k in range(max_lag + 1):
        pair = pd.concat([x.shift(k), y], axis=1).dropna()
        if window is not None:
            pair = pair.loc[window[0]:window[1]]
        r = pair.iloc[:, 0].corr(pair.iloc[:, 1])
        rows.append({"lag": k, "r": r, "n": len(pair), "band": 1.96 / np.sqrt(len(pair))})
    return pd.DataFrame(rows).set_index("lag")


def e8_cross_correlation(merged: pd.DataFrame, r1: pd.Series, m: Metrics):
    """E8. Lagged cross-correlation of news intensity (t-k) against transit volume (t).

    Run first on the Oct 2023 - Mar 2024 onset window: if conflict intensity
    rises before the Bab el-Mandeb collapse, the premise holds with no model.
    """
    y = merged["bem_n_total"].astype("float64")
    news_vars = ["news_maritime_conflict", "news_maritime_events", "news_yemen_abroad_conflict",
                 "news_yemen_abroad_events", "news_conflict_score", "news_material_conflict",
                 "news_assault", "news_events", "news_geo_yem"]
    rows, curves = [], {}
    for v in news_vars:
        x = merged[v].astype("float64")
        for label, xs, ys, win in [
            ("onset_window_levels", x, y, config.E8_WINDOW),
            ("full_record_diff", x.diff(), y.diff(), None),
            ("full_record_levels_vs_r1", x, r1, None),
        ]:
            c = _ccf(xs, ys, config.MAX_LAG, win)
            curves[(v, label)] = c
            k_min = c["r"].idxmin()
            k_abs = c["r"].abs().idxmax()
            rows.append({"news": v, "setting": label, "r_lag0": c.at[0, "r"], "most_negative_lag": k_min,
                         "most_negative_r": c.at[k_min, "r"], "max_abs_lag": k_abs,
                         "max_abs_r": c.at[k_abs, "r"], "band": c["band"].mean()})
    table = pd.DataFrame(rows)
    save_table(table, "E08_cross_correlation", index=False)

    breakout = _onset_breakout(merged, [E8_HEADLINE, "news_yemen_abroad_conflict", "news_conflict_score"])
    save_table(breakout, "E08_onset_breakout")

    # Figure: onset-window series indexed to the pre-crisis baseline + CCF in the window + CCF on differences
    head = E8_HEADLINE
    w0, w1 = config.E8_WINDOW
    base = (pd.Timestamp("2023-06-01"), w0 - pd.Timedelta(days=1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axes[0]
    for col, color, name in [("bem_n_total", CP_COLORS["bem"], "Bab el-Mandeb transits"),
                             (head, INK_2, "Maritime conflict (Goldstein-weighted)"),
                             ("news_yemen_abroad_conflict", "#4a3aa7", "Yemeni actors abroad (conflict)")]:
        ma = merged[col].astype("float64").rolling(config.SHORT_WINDOW).mean()
        idx = (ma / ma.loc[base[0]:base[1]].mean()).loc[w0:w1]
        ax.plot(idx.index, idx, color=color, lw=1.5, label=name)
        d = breakout.at[col, "breakout_3sd"]
        if pd.notna(d):
            ax.plot(d, idx.loc[d], marker="o", ms=6, color=color, mec="white", mew=1.2, zorder=4)
    ax.set_yscale("log")
    ax.axhline(1, color=MUTED, lw=0.8)
    ev = risk_index.load_events()
    for e in ev[ev["kind"] == "marker"].itertuples():
        if w0 <= e.event_date <= w1:
            ax.axvline(e.event_date, color=MUTED, lw=0.8, ls=":")
            ax.text(e.event_date, 1.0, e.event_id, transform=ax.get_xaxis_transform(), fontsize=7,
                    color=INK_2, ha="center", va="bottom")
    ax.set_ylabel("7-day mean / Jun-Sep 2023 mean (log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.text(0.01, 0.02, "dots: sustained 3 sd breakout", transform=ax.transAxes, fontsize=7, color=INK_2)
    ax.set_title("E8  Onset window, Oct 2023 - Mar 2024", pad=12)
    for ax, key, title in [(axes[1], (head, "onset_window_levels"), "CCF in onset window (levels)"),
                           (axes[2], (head, "full_record_diff"), "CCF full record (first differences)")]:
        c = curves[key]
        ax.bar(c.index, c["r"], color=CP_COLORS["bem"], width=0.7)
        ax.fill_between(c.index, -c["band"], c["band"], color=MUTED, alpha=0.2, lw=0, label="95% band")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("lag k (news at t-k vs transits at t)")
        ax.set_title(title)
        ax.legend(loc="upper right")
    axes[1].set_ylabel("correlation")
    fig.tight_layout()
    save_fig(fig, "E08_lagged_cross_correlation")

    m.log("E8", results=table.round(4).to_dict(orient="records"),
          onset_breakout=breakout.astype(str).to_dict(orient="index"))


def _onset_breakout(merged: pd.DataFrame, news_cols, ks=(2, 3, 4), hold: int = 14) -> pd.DataFrame:
    """First day in the onset window each 7-day-mean series leaves its pre-crisis band
    and stays out of it for at least ``hold`` consecutive days.

    Band = mean +/- k sd of the 7-day mean over the pre-crisis baseline window
    (Jun-Sep 2023, before the onset window starts). News breaks out upward,
    transits downward. The hold rule stops a one-day blip from counting; several
    k are reported so the threshold choice is visible.
    """
    w0, w1 = config.E8_WINDOW
    base = (pd.Timestamp("2023-06-01"), w0 - pd.Timedelta(days=1))
    rows = {}
    for col, direction in [(c, 1) for c in news_cols] + [("bem_n_total", -1), ("suez_n_total", -1)]:
        ma = merged[col].astype("float64").rolling(config.SHORT_WINDOW).mean()
        ref = ma.loc[base[0]:base[1]]
        win = ma.loc[w0:w1]
        rows[col] = {}
        for k in ks:
            hit = win > ref.mean() + k * ref.std() if direction > 0 else win < ref.mean() - k * ref.std()
            held = hit[::-1].rolling(hold, min_periods=hold).min()[::-1] == 1   # hit today and next hold-1 days
            rows[col][f"breakout_{k}sd"] = win.index[held.values].min()
    out = pd.DataFrame(rows).T
    transit = out.loc["bem_n_total", "breakout_3sd"]
    out["lead_days_vs_bem_3sd"] = [(transit - d).days if pd.notna(d) else None for d in out["breakout_3sd"]]
    return out


# ------------------------------------------------------------------ E9
def e9_known_events(r1: pd.Series, events: pd.DataFrame, m: Metrics):
    """E9. R1 must peak during the documented disruptions."""
    check = risk_index.known_event_check(r1, events)
    top = risk_index.top_days(r1, 12)
    yearly = r1.dropna().groupby(r1.dropna().index.year).mean()
    save_table(check, "E09_known_events", index=False)
    save_table(top, "E09_top12_days", index=False)
    save_table(yearly.rename("r1_mean").to_frame(), "E09_r1_yearly_mean")

    s = r1.dropna()
    fig, ax = plt.subplots(figsize=(11, 4))
    shade_events(ax)
    ax.plot(s.index, s, color=CP_COLORS["bem"], lw=0.7)
    for q, name in [(0.9, "90th pct"), (0.99, "99th pct")]:
        ax.axhline(s.quantile(q), color=MUTED, lw=0.8, ls="--")
        ax.text(s.index[0], s.quantile(q), f" {name}", color=INK_2, fontsize=7, va="bottom")
    for e in events[events["kind"] == "marker"].itertuples():
        ax.axvline(e.event_date, color=MUTED, lw=0.6, ls=":")
    for r in check.itertuples():
        ax.annotate(f"peak {r.peak:.2f}\n({r.peak_percentile:.1f} pct)", (pd.Timestamp(r.peak_date), r.peak),
                    xytext=(8, -2), textcoords="offset points", fontsize=7, color=INK_2)
    ax.set_ylabel("R1 (0-10)")
    ax.set_ylim(0, 10)
    _year_axis(ax)
    ax.set_title("E9  R1 against documented disruptions (dotted = dated incidents)", pad=14)
    save_fig(fig, "E09_r1_known_events")

    m.log("E9", events=check.round(4).to_dict(orient="records"),
          top12=[str(d) for d in top["date"]], top12_years=top["date"].map(lambda d: d.year)
          .value_counts().to_dict(), r1_yearly_mean=yearly.round(2).to_dict())


# ------------------------------------------------------------------ E10
def e10_sensitivity(merged: pd.DataFrame, m: Metrics):
    """E10. Perturb each weight by +/-0.1; measure stability of the top-risk day set."""
    res = risk_index.weight_sensitivity(merged)
    save_table(res, "E10_weight_sensitivity", index=False)
    k = config.TOP_K
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in [(axes[0], "spearman", "Spearman rank correlation with base R1"),
                           (axes[1], f"jaccard_top{k}", f"Jaccard overlap of top-{k} days")]:
        grid = res.pivot(index="w_transit_drop", columns="w_cape_uplift", values=col).sort_index(ascending=False)
        lo = min(0.5, grid.values.min())
        ax.imshow(grid, cmap=sequential_cmap(), vmin=lo, vmax=1)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid.iat[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if v > lo + 0.6 * (1 - lo) else INK_2)
        ax.set_xticks(range(grid.shape[1]), grid.columns)
        ax.set_yticks(range(grid.shape[0]), grid.index)
        ax.set_xlabel("CapeUplift weight")
        ax.set_ylabel("TransitDrop weight")
        ax.grid(False)
        ax.set_title(title, fontsize=9)
    fig.suptitle("E10  Sensitivity of R1 to +/-0.1 weight perturbations", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "E10_weight_sensitivity")
    others = res[~((res["w_transit_drop"] == config.W_TRANSIT_DROP) & (res["w_cape_uplift"] == config.W_CAPE_UPLIFT))]
    m.log("E10", min_spearman=others["spearman"].min(), min_jaccard_topk=others[f"jaccard_top{k}"].min(),
          min_jaccard_top12=others["jaccard_top12"].min(), grid=res.round(4).to_dict(orient="records"))


def run_all(merged, r1, pw_raw, events, m: Metrics):
    e1_summary(merged, m)
    e2_distributions(merged, m)
    e3_timeseries(merged, m)
    e4_seasonality(merged, m)
    e5_stationarity(merged, r1, m)
    e6_autocorrelation(r1, m)
    e7_correlation(merged, r1, pw_raw, m)
    e8_cross_correlation(merged, r1, m)
    e9_known_events(r1, events, m)
    e10_sensitivity(merged, m)
    log.info("EDA: E1-E10 figures written to %s", config.FIG_DIR)
