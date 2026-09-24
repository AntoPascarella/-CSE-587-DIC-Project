"""R1, the Composite Disruption Risk Index (physical only), plus its validation.

    R1_t = clip(10 * (0.65 * TransitDrop_t + 0.35 * CapeUplift_t), 0, 10)

    TransitDrop = mean of max(0, 1 - X_t / baseline_t) over Bab el-Mandeb and Suez
    CapeUplift  = max(0, CAPE_t / baseline_t - 1)
    baseline    = 365-day trailing mean of daily n_total, min_periods = 180

Each component is min-max normalised with training-period bounds before
weighting. R1 is built from PortWatch transit counts ONLY: no news column may
enter it, otherwise a news-feature model would be handed part of the answer.

E9 (known-event check) and E10 (weight sensitivity) are computed here and
plotted in eda.py.
"""
import pandas as pd
from scipy import stats

from . import config

TRANSIT_COLS = {cp: f"{cp}_n_total" for cp in ("bem", "suez", "cape")}


def _transits(df: pd.DataFrame) -> pd.DataFrame:
    """Select the three daily transit series. Target purity guard: nothing else is read."""
    out = df[list(TRANSIT_COLS.values())].astype("float64")
    out.columns = list(TRANSIT_COLS)
    return out


def components(df: pd.DataFrame) -> pd.DataFrame:
    """Raw (un-normalised) TransitDrop and CapeUplift, NaN during the warm-up."""
    x = _transits(df)
    base = x.rolling(config.BASELINE_WINDOW, min_periods=config.BASELINE_MIN_PERIODS).mean()
    drop_bem = (1 - x["bem"] / base["bem"]).clip(lower=0)
    drop_suez = (1 - x["suez"] / base["suez"]).clip(lower=0)
    return pd.DataFrame({
        "drop_bem": drop_bem,
        "drop_suez": drop_suez,
        # mean, not max: max lets the 11-day Ever Given closure crowd the top days
        "transit_drop": (drop_bem + drop_suez) / 2,
        "cape_uplift": (x["cape"] / base["cape"] - 1).clip(lower=0),
    })


def train_bounds(comp: pd.DataFrame) -> pd.DataFrame:
    """Min-max bounds of each component over the training period only."""
    tr = comp.loc[:config.TRAIN_END, ["transit_drop", "cape_uplift"]].dropna()
    return pd.DataFrame({"min": tr.min(), "max": tr.max()})


def compute_r1(df: pd.DataFrame, w_td: float = config.W_TRANSIT_DROP,
               w_cu: float = config.W_CAPE_UPLIFT, comp: pd.DataFrame | None = None) -> pd.Series:
    """R1 on 0-10. NaN for the first BASELINE_MIN_PERIODS - 1 days."""
    comp = components(df) if comp is None else comp
    b = train_bounds(comp)
    norm = lambda c: (comp[c] - b.at[c, "min"]) / (b.at[c, "max"] - b.at[c, "min"])
    r1 = 10 * (w_td * norm("transit_drop") + w_cu * norm("cape_uplift"))
    # Guard, not a correction: on this data nothing leaves [0, 10].
    return r1.clip(0, 10).rename("r1")


# ------------------------------------------------------------------ E9
def known_event_check(r1: pd.Series, events: pd.DataFrame) -> pd.DataFrame:
    """Peak, peak date, window mean and whole-record percentile of each event window."""
    r = r1.dropna()
    rank = r.rank(ascending=False, method="min")
    rows = []
    for ev in events[events["kind"] == "window"].itertuples():
        w = r.loc[ev.window_start:ev.window_end]
        if w.empty:
            continue
        peak_date = w.idxmax()
        rows.append({
            "event": ev.event,
            "window_start": ev.window_start.date(), "window_end": ev.window_end.date(),
            "peak": w.max(), "peak_date": peak_date.date(), "window_mean": w.mean(),
            "peak_percentile": stats.percentileofscore(r, w.max(), kind="weak"),
            "peak_rank": int(rank[peak_date]), "days_in_record": len(r),
        })
    return pd.DataFrame(rows)


def top_days(r1: pd.Series, k: int = 12) -> pd.DataFrame:
    top = r1.dropna().nlargest(k)
    return pd.DataFrame({"date": top.index.date, "r1": top.values})


# ------------------------------------------------------------------ E10
def weight_sensitivity(df: pd.DataFrame, delta: float = config.WEIGHT_DELTA,
                       k: int = config.TOP_K) -> pd.DataFrame:
    """Perturb each weight by -delta, 0, +delta and compare with the base index.

    Reports Spearman rank correlation with the base R1 and the Jaccard overlap of
    the top-k and top-12 day sets. Weights are not renormalised: a common scale
    factor cannot change a ranking, so only the ratio matters.
    """
    comp = components(df)
    base = compute_r1(df, comp=comp).dropna()
    top_base, top12_base = set(base.nlargest(k).index), set(base.nlargest(12).index)
    rows = []
    for d_td in (-delta, 0.0, delta):
        for d_cu in (-delta, 0.0, delta):
            w_td, w_cu = config.W_TRANSIT_DROP + d_td, config.W_CAPE_UPLIFT + d_cu
            r = compute_r1(df, w_td, w_cu, comp=comp).dropna()
            top, top12 = set(r.nlargest(k).index), set(r.nlargest(12).index)
            rows.append({
                "w_transit_drop": round(w_td, 2), "w_cape_uplift": round(w_cu, 2),
                "spearman": stats.spearmanr(base, r.loc[base.index]).statistic,
                f"jaccard_top{k}": len(top & top_base) / len(top | top_base),
                "jaccard_top12": len(top12 & top12_base) / len(top12 | top12_base),
                "top12_in_2024": int(sum(d.year == 2024 for d in top12)),
                "mean_r1": r.mean(),
            })
    return pd.DataFrame(rows)


def load_events(path=config.DISRUPTION_EVENTS_CSV) -> pd.DataFrame:
    """Verified events. kind == 'window' rows are validated in E9; 'marker' rows are dated annotations."""
    return pd.read_csv(path, parse_dates=["event_date", "window_start", "window_end"])
