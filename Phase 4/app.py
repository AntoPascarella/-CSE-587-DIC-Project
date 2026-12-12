"""Chokepoint Risk Monitor - Phase 4 data product (CSE 4/587, Fall 2026).

    streamlit run app.py

Shows how disrupted the Red Sea shipping route is today (R1, 0-10), what the
Phase 2 models expect seven days ahead, and whether news about the region shows
a sustained anomaly, the signal that came 56 days before the 2023 traffic
collapse. Users can upload their own PortWatch export and news file, filter the
history, run what-if scenarios and check the models.
"""
from __future__ import annotations

import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from monitor import alerts as A, config as C, models as M, pipeline as P

st.set_page_config(page_title="Chokepoint Risk Monitor", layout="wide")

# ---------------------------------------------------------------- look and feel
BLUE, LIGHT, SALMON, GREY = "#2f6fd1", "#8ec5ff", "#f4a49a", "#7d8590"
PAGES = ["Overview", "History", "What-if", "Model", "About"]

st.markdown("""
<style>
.block-container {padding-top: 2.6rem; padding-bottom: 2rem; max-width: 1200px;}
h1 {font-weight: 700; letter-spacing: -0.5px;}
h3 {font-size: 1.05rem !important; font-weight: 600; margin-bottom: .2rem;}
.card {background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.09);
    border-radius: 12px; padding: 14px 18px; height: 100%;}
.card .label {font-size: .8rem; opacity: .65; margin-bottom: 2px;}
.card .value {font-size: 1.9rem; font-weight: 600; line-height: 1.25;}
.card .note {font-size: .8rem; opacity: .65; margin-top: 2px;}
.card .value.hot {color: #f4a49a;}
/* sidebar menu: radio styled as a list */
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stRadio),
section[data-testid="stSidebar"] .stRadio {width: 100% !important;}
section[data-testid="stSidebar"] div[role="radiogroup"] {gap: 4px; flex-direction: column; width: 100% !important;}
section[data-testid="stSidebar"] div[role="radiogroup"] > * {width: 100%;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {padding: 9px 14px; border-radius: 8px;
    width: 100% !important; margin: 0; cursor: pointer; display: flex;}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {display: none;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background: rgba(255,255,255,0.05);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {background: #f05d52;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {color: white; font-weight: 600;}
.reading {font-size: 1.02rem; line-height: 1.6; opacity: .9; margin: .4rem 0 1.2rem 0;}
.muted {opacity: .6; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)


def card(col, label: str, value: str, note: str = "", hot: bool = False) -> None:
    col.markdown(f'<div class="card"><div class="label">{label}</div>'
                 f'<div class="value{" hot" if hot else ""}">{value}</div>'
                 f'<div class="note">{note or "&nbsp;"}</div></div>', unsafe_allow_html=True)


def chart(c: alt.Chart, height: int = 300) -> None:
    st.altair_chart(c.properties(height=height).configure_view(strokeWidth=0)
                    .configure_axis(grid=True, gridOpacity=0.12, domain=False, tickSize=0,
                                    labelPadding=6, titleFontWeight="normal")
                    .configure_legend(orient="top", title=None, symbolSize=60),
                    use_container_width=True)


# ---------------------------------------------------------------- data and models
@st.cache_data(show_spinner=False)
def read_portwatch(raw: bytes | None) -> pd.DataFrame:
    return P.load_portwatch(raw if raw is not None else C.PORTWATCH_CSV)


@st.cache_data(show_spinner=False)
def read_news(raw: bytes | None) -> pd.DataFrame:
    return P.load_news(raw if raw is not None else C.NEWS_CSV)


def _load_saved() -> tuple[dict, dict]:
    meta = json.loads(C.META_JSON.read_text())
    mods = {"ridge": joblib.load(C.MODEL_DIR / "ridge.joblib"),
            "svr": joblib.load(C.MODEL_DIR / "svr.joblib"),
            "baseline": meta["baseline_mean"]}
    return mods, meta


@st.cache_resource(show_spinner="Training the Phase 2 models (first run only, about 30 s)...")
def load_models() -> tuple[dict, dict]:
    try:
        return _load_saved()
    except Exception:  # missing files or saved with another scikit-learn version: retrain
        import train_models
        train_models.main()
        return _load_saved()


@st.cache_data(show_spinner="Scoring news with the Isolation Forest (10-20 s)...")
def news_scores(news: pd.DataFrame) -> dict:
    cache = C.MODEL_DIR / "alert_cache.joblib"
    if cache.exists():
        sc = joblib.load(cache)
        idx = sc["score"].index
        if news.index.min() == idx.min() and news.index.max() == idx.max() and len(news) == len(idx):
            return sc
    return A.monthly_scores(news)


@st.cache_resource(show_spinner="Retraining...")
def custom_models(_df: pd.DataFrame, key: str, train_end, alpha, svr_c):
    return M.fit(_df, train_end=train_end, alpha=alpha, svr_c=svr_c)


def chg(x: float, suffix: str = "") -> str:
    return "no change" if abs(x) < 0.05 else f"{x:+.1f}{suffix}"


mods, meta = load_models()
bounds = meta["r1_bounds"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Chokepoint Risk Monitor")
    st.markdown('<p class="muted">Bab el-Mandeb · Suez Canal · Cape of Good Hope</p>',
                unsafe_allow_html=True)
    page = st.radio("Menu", PAGES, label_visibility="collapsed")
    st.write("")
    with st.expander("Your data"):
        pw_file = st.file_uploader("PortWatch daily chokepoint CSV", type="csv",
                                   help="The daily chokepoint export from portwatch.imf.org. "
                                        "Other chokepoints are ignored.")
        news_file = st.file_uploader("Daily news features CSV (optional)", type="csv",
                                     help="date + news_maritime_conflict, news_yemen_abroad_conflict, "
                                          "news_conflict_score, news_tone_mean")
        extend = st.checkbox("Add to bundled history", value=True,
                             help="R1 compares each day with its trailing 1-year average, so short "
                                  "files need the bundled history.")
        bpw = pd.read_csv(C.PORTWATCH_CSV, encoding="utf-8-sig")
        bpw = bpw[bpw["portid"].isin(C.CHOKEPOINTS)].tail(90)
        bn = pd.read_csv(C.NEWS_CSV)[["date", *C.NEWS_COLS, "news_outage"]].tail(30)
        st.download_button("Download PortWatch template", bpw.to_csv(index=False).encode(),
                           "portwatch_template.csv", "text/csv", use_container_width=True)
        st.download_button("Download news template", bn.to_csv(index=False).encode(),
                           "news_template.csv", "text/csv", use_container_width=True)
    with st.expander("Settings"):
        model_key = st.selectbox("Forecast model", ["svr", "ridge"], format_func=C.MODEL_LABELS.get,
                                 help="The two tuned Phase 2 models. Linear SVR had the lowest "
                                      "test error of the learned models.")
        sens = st.select_slider("Alert sensitivity", options=[0.02, 0.03, 0.05, 0.08, 0.10],
                                value=C.CONTAMINATION, format_func=lambda v: f"top {v:.0%} of days",
                                help="A news day is unusual if its anomaly score is in this top share "
                                     "of all earlier days (Phase 2: 5%).")
        persist_k = st.slider("Unusual days per week to raise the alert", 2, 6, C.PERSIST_K)

# ---------------------------------------------------------------- working frame
try:
    pw_new = read_portwatch(pw_file.getvalue()) if pw_file else None
    news_new = read_news(news_file.getvalue()) if news_file else None
    pw_base, news_base = read_portwatch(None), read_news(None)
    pw = P.combine(pw_base, pw_new) if extend else (pw_new if pw_new is not None else pw_base)
    news = P.combine(news_base, news_new) if extend else news_new
    df, _ = P.build_features(P.merge(pw, news), bounds)
except P.InputError as e:
    st.error(f"Could not read your file: {e}")
    st.stop()
if len(df) < 30:
    st.error("Not enough data: R1 needs at least 180 days of history. Tick 'Add to bundled "
             "history' or upload a longer file.")
    st.stop()

preds = M.predict(mods, df)
if df["news_missing"].mean() < 1:
    al = A.alert_series(news_scores(df[C.NEWS_COLS]), contamination=sens, k=persist_k)
    df = df.join(al[["anomaly", "alert"]])
    df.loc[df["news_missing"] == 1, ["anomaly", "alert"]] = np.nan
else:
    df[["anomaly", "alert"]] = np.nan
eps = A.episodes(df["alert"], df["r1_ma7"])
if eps.empty:
    eps = pd.DataFrame(columns=["start", "end", "days", "R1 at start", "max R1 30-90 days later",
                                "warning lead (days)", "outcome"])

last = df.index.max()
row = df.loc[last]
fc = preds[model_key]
fc_target = fc.copy()
fc_target.index = fc.index + pd.Timedelta(days=C.HORIZON)
model_name = C.MODEL_LABELS[model_key]

with st.sidebar:
    st.markdown(f'<p class="muted">Data through {last:%d %b %Y} · {len(df):,} days'
                + (f"<br>Your PortWatch file: {pw_new.index.min():%d %b %Y} to {pw_new.index.max():%d %b %Y}"
                   if pw_new is not None else "")
                + (f"<br>Your news file: {news_new.index.min():%d %b %Y} to {news_new.index.max():%d %b %Y}"
                   if news_new is not None else "")
                + "</p>", unsafe_allow_html=True)


def header(title: str, sub: str) -> None:
    st.title(title)
    st.markdown(f'<p class="muted">{sub}</p>', unsafe_allow_html=True)


# ======================================================================== Overview
if page == "Overview":
    header("Red Sea route: risk today",
           f"Data through {last:%A %d %B %Y}. R1 is a 0-10 disruption index built from ship counts.")
    alert_txt = ("no news data" if pd.isna(row["alert"]) else ("On" if row["alert"] == 1 else "Off"))
    unusual = int(np.nansum(df["anomaly"].iloc[-7:]))
    c1, c2, c3, c4 = st.columns(4)
    card(c1, "R1 today", f"{row['r1']:.1f}", P.band(float(row["r1"])))
    card(c2, "7-day average", f"{row['r1_ma7']:.1f}", P.band(float(row["r1_ma7"])))
    card(c3, "Forecast, 7 days ahead", f"{fc.loc[last]:.1f}", model_name)
    card(c4, "News alert", alert_txt, f"{unusual} of last 7 days unusual", hot=row["alert"] == 1)

    drops = {cp: row[f"{cp}_ma7"] / row[f"{cp}_ma365"] - 1 for cp in C.CPS}
    level = P.band(float(row["r1_ma7"])).lower()
    news_line = ("No news data for the latest days, so there is no news alert."
                 if pd.isna(row["alert"]) else
                 "The news alert is **on**: news about the region has been unusual on most recent days. "
                 "In 2023 the one long alert came 56 days before the index rose above 2, so watch whether "
                 "it lasts beyond two weeks." if row["alert"] == 1 else
                 "The news alert is off: recent news looks like earlier periods.")
    st.markdown(
        f'<div class="reading">This week the route is <b>{level}</b>. Bab el-Mandeb traffic is '
        f'{abs(drops["bem"]):.0%} {"below" if drops["bem"] < 0 else "above"} its 1-year average and Suez '
        f'{abs(drops["suez"]):.0%} {"below" if drops["suez"] < 0 else "above"}. '
        + news_line.replace("**on**", "<b>on</b>") + "</div>", unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### Disruption index, last 90 days and next 7")
        recent = pd.DataFrame({"7-day average": df["r1_ma7"],
                               f"Forecast ({model_name})": fc_target.rolling(7, min_periods=1).mean()}
                              ).loc[last - pd.Timedelta(days=90):]
        recent = recent.rename_axis("date").reset_index().melt("date", var_name="series", value_name="R1")
        names = ["7-day average", f"Forecast ({model_name})"]
        lines = alt.Chart(recent.dropna()).mark_line(strokeWidth=2).encode(
            x=alt.X("date:T", title=None), y=alt.Y("R1:Q", title=None),
            color=alt.Color("series:N", scale=alt.Scale(domain=names, range=[LIGHT, SALMON])),
            tooltip=[alt.Tooltip("date:T"), "series:N", alt.Tooltip("R1:Q", format=".2f")])
        today = alt.Chart(pd.DataFrame({"date": [last]})).mark_rule(color=GREY, strokeDash=[3, 3]).encode(x="date:T")
        chart(lines + today)
    with right:
        st.markdown("### Traffic vs 1-year normal")
        tv = pd.DataFrame({"chokepoint": [C.CP_NAMES[c] for c in C.CPS],
                           "change": [drops[c] for c in C.CPS],
                           "ships": [row[f"{c}_ma7"] for c in C.CPS],
                           "normal": [row[f"{c}_ma365"] for c in C.CPS]})
        tv["label"] = [f"{c:+.0%}" for c in tv.change]
        lim = max(0.3, float(tv["change"].abs().max()) * 1.6)
        base = alt.Chart(tv).encode(
            x=alt.X("change:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[-lim, lim])),
            y=alt.Y("chokepoint:N", title=None, sort=None, axis=alt.Axis(labelFontSize=12)))
        tv["zero"] = 0.0
        text = (alt.Chart(tv[tv.change < 0]).mark_text(align="left", dx=8, color="#c9ccd1", fontSize=12)
                .encode(x="zero:Q", y=alt.Y("chokepoint:N", sort=None), text="label:N")
                + alt.Chart(tv[tv.change >= 0]).mark_text(align="right", dx=-8, color="#c9ccd1", fontSize=12)
                .encode(x="zero:Q", y=alt.Y("chokepoint:N", sort=None), text="label:N"))
        bars = base.mark_bar(cornerRadius=3, height=26).encode(
            color=alt.condition(alt.datum.change < 0, alt.value(SALMON), alt.value(LIGHT)),
            tooltip=["chokepoint:N", alt.Tooltip("ships:Q", format=".0f", title="ships/day (7-day)"),
                     alt.Tooltip("normal:Q", format=".0f", title="ships/day (1-year)"),
                     alt.Tooltip("change:Q", format="+.0%")])
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=GREY, opacity=.5).encode(x="x:Q")
        chart(bars + zero + text, height=300)

# ======================================================================== History
elif page == "History":
    header("History and news alerts",
           "Shaded periods are news alerts. Dashed lines are verified events (hover for details).")
    f1, f2 = st.columns([3, 1])
    lo, hi = f1.slider("Period", min_value=df.index.min().date(), max_value=last.date(),
                       value=(pd.Timestamp("2023-06-01").date(), last.date()), format="MMM YYYY",
                       label_visibility="collapsed")
    show_fc = (f2.toggle if hasattr(st, "toggle") else f2.checkbox)("Show forecast", value=False)
    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    layers = []
    if len(eps):
        e = eps.copy()
        e["start"], e["end"] = pd.to_datetime(e["start"]), pd.to_datetime(e["end"]) + pd.Timedelta(days=1)
        e = e[(e["end"] >= lo) & (e["start"] <= hi)]
        e["start"], e["end"] = e["start"].clip(lower=lo), e["end"].clip(upper=hi)
        layers.append(alt.Chart(e).mark_rect(opacity=0.22, color=SALMON).encode(
            x="start:T", x2="end:T",
            tooltip=[alt.Tooltip("start:T", title="alert from"), alt.Tooltip("end:T", title="to"),
                     "days:Q", "outcome:N"]))
    series = {"7-day average": df["r1_ma7"].loc[lo:hi]}
    if show_fc:
        series[f"Forecast ({model_name})"] = fc_target.loc[lo:hi].rolling(7, min_periods=1).mean()
    long = pd.DataFrame(series).rename_axis("date").reset_index().melt("date", var_name="series", value_name="R1")
    names = list(series)
    layers.append(alt.Chart(long.dropna()).mark_line(strokeWidth=1.8).encode(
        x=alt.X("date:T", title=None), y=alt.Y("R1:Q", title=None),
        color=alt.Color("series:N", scale=alt.Scale(domain=names, range=[LIGHT, SALMON][:len(names)])),
        tooltip=[alt.Tooltip("date:T"), "series:N", alt.Tooltip("R1:Q", format=".2f")]))
    ev = pd.read_csv(C.EVENTS_CSV, parse_dates=["event_date"])
    ev = ev[(ev["event_date"] >= lo) & (ev["event_date"] <= hi)]
    layers.append(alt.Chart(ev).mark_rule(color=GREY, strokeDash=[4, 3]).encode(
        x="event_date:T", tooltip=["event:N", alt.Tooltip("event_date:T"), "description:N"]))
    chart(alt.layer(*layers), height=340)

    st.markdown("### Alert episodes")
    st.markdown('<p class="muted">Judged by R1 30-90 days after the start: <i>true alert</i> if the '
                '7-day average rose above 2, <i>false alarm</i> if not, <i>R1 already high</i> if the '
                'route was already disrupted.</p>', unsafe_allow_html=True)
    outcomes = sorted(eps["outcome"].unique())
    pick = st.segmented_control("Outcome", ["All", *outcomes], default="All",
                                label_visibility="collapsed") if hasattr(st, "segmented_control") \
        else st.selectbox("Outcome", ["All", *outcomes])
    shown = eps if pick in (None, "All") else eps[eps["outcome"] == pick]
    st.dataframe(shown.astype(object).where(shown.notna(), "–"), use_container_width=True, hide_index=True)

# ======================================================================== What-if
elif page == "What-if":
    header("What-if scenarios",
           "Set traffic relative to its 1-year normal and the level of conflict news, "
           "and see R1 and the 7-day forecasts.")
    presets = {"Latest week": None, "Normal traffic (Oct 2019)": "2019-10-15",
               "News surge, calm traffic (Nov 2023)": "2023-11-20",
               "Red Sea crisis peak (Mar 2024)": "2024-03-01"}

    def wk(day, col) -> int:
        return int(round(df.loc[:pd.Timestamp(day), col].iloc[-7:].mean()))

    def apply_preset():
        day = presets.get(st.session_state.get("wi_preset", "Latest week")) or last
        r = df.loc[pd.Timestamp(day)]
        for cp in C.CPS:
            st.session_state[f"wi_{cp}"] = int(max(-100, min(150, round(100 * (r[f"{cp}_ma7"] / r[f"{cp}_ma365"] - 1)))))
        st.session_state["wi_mc"] = min(20000, wk(day, "news_maritime_conflict"))
        st.session_state["wi_ya"] = min(40000, wk(day, "news_yemen_abroad_conflict"))

    st.selectbox("Start from", list(presets), key="wi_preset", on_change=apply_preset)
    if "wi_bem" not in st.session_state:
        apply_preset()
    out_box = st.container()
    st.write("")
    w1, w2 = st.columns(2, gap="large")
    val = {}
    with w1:
        st.markdown("### Ship traffic vs normal")
        for cp in C.CPS:
            p = st.slider(f"{C.CP_NAMES[cp]} (normal {row[f'{cp}_ma365']:.0f} ships/day)", -100, 150,
                          key=f"wi_{cp}", format="%+d%%")
            val[cp] = row[f"{cp}_ma365"] * (1 + p / 100)
    with w2:
        st.markdown("### Conflict news per day")
        tr = df[df.index <= C.TRAIN_END]
        mc = st.slider(f"Maritime conflict (2019-24 median {tr['news_maritime_conflict'].median():,.0f})",
                       0, 20000, step=100, key="wi_mc")
        ya = st.slider(f"Yemeni-actor conflict abroad (median {tr['news_yemen_abroad_conflict'].median():,.0f})",
                       0, 40000, step=200, key="wi_ya")

    def scenario(v: dict, mc_: float, ya_: float) -> pd.Series:
        r = row.copy()
        for cp in C.CPS:
            r[f"{cp}_n_total"] = r[f"{cp}_ma7"] = v[cp]
            r[f"{cp}_ratio365"] = v[cp] / row[f"{cp}_ma365"]
        r["drop_bem"] = max(0.0, 1 - r["bem_ratio365"])
        r["drop_suez"] = max(0.0, 1 - r["suez_ratio365"])
        r["transit_drop"] = (r["drop_bem"] + r["drop_suez"]) / 2
        r["cape_uplift"] = max(0.0, r["cape_ratio365"] - 1)
        for c in ["news_maritime_conflict", "news_maritime_conflict_lag1",
                  "news_maritime_conflict_lag3", "news_maritime_conflict_lag7"]:
            r[c] = mc_
        for c in ["news_yemen_abroad_conflict_lag1", "news_yemen_abroad_conflict_lag7"]:
            r[c] = ya_
        r["news_outage"] = 0
        r["r1"] = float(P.r1_from_components(r["transit_drop"], r["cape_uplift"], bounds))
        return r

    ref = scenario({cp: row[f"{cp}_ma7"] for cp in C.CPS}, wk(last, "news_maritime_conflict"),
                   wk(last, "news_yemen_abroad_conflict"))
    sc = scenario(val, mc, ya)
    frame = pd.DataFrame([ref, sc])
    out = {k: np.clip(mods[k].predict(frame[C.FEATURES]), 0, 10) for k in ("ridge", "svr")}
    with out_box:
        k1, k2, k3 = st.columns(3)
        card(k1, "R1 in this scenario", f"{sc['r1']:.1f}",
             f"{P.band(sc['r1'])} · {chg(sc['r1'] - ref['r1'], ' vs latest week')}", hot=sc["r1"] >= 4)
        card(k2, "Ridge, 7 days ahead", f"{out['ridge'][1]:.1f}", chg(out['ridge'][1] - out['ridge'][0], " vs latest week"))
        card(k3, "Linear SVR, 7 days ahead", f"{out['svr'][1]:.1f}", chg(out['svr'][1] - out['svr'][0], " vs latest week"))
        st.markdown('<p class="muted">R1 reads ship traffic only, so news moves the forecasts but not R1 itself. Here R1 is computed from the weekly mean traffic, so it can differ a little from the 7-day average of daily R1.</p>',
                    unsafe_allow_html=True)

# ======================================================================== Model
elif page == "Model":
    header("How good are the forecasts?",
           "Errors on days whose outcome (R1 seven days later) is known. Lower is better.")
    e_lo, e_hi = st.slider("Evaluation period", min_value=df.index.min().date(), max_value=last.date(),
                           value=(pd.Timestamp("2025-01-01").date(), last.date()), format="MMM YYYY")
    keys = ["svr", "ridge", "baseline"]
    tbl = M.evaluate(preds[keys], df, e_lo, e_hi)
    best = tbl["RMSE"].idxmin()
    m1, m2, m3 = st.columns(3)
    for col, k in zip((m1, m2, m3), keys):
        name = C.MODEL_LABELS[k]
        card(col, f"{name}, RMSE", f"{tbl.loc[name, 'RMSE']:.3f}",
             f"MAE {tbl.loc[name, 'MAE']:.3f}" + (" · lowest error" if name == best else ""))
    if pd.Timestamp(e_lo) <= C.TRAIN_END:
        st.caption("This period includes training days (to 31 Dec 2024), so errors there look better "
                   "than on new data.")

    ev = df.loc[pd.Timestamp(e_lo):pd.Timestamp(e_hi)]
    ev = ev[ev[C.TARGET].notna()]
    cmp = pd.DataFrame({"Actual": ev[C.TARGET], model_name: preds.loc[ev.index, model_key]}
                       ).rolling(7, min_periods=1).mean()
    cmp.index = cmp.index + pd.Timedelta(days=C.HORIZON)
    names = list(cmp.columns)
    cmp = cmp.rename_axis("date").reset_index().melt("date", var_name="series", value_name="R1")
    st.markdown(f"### Actual vs {model_name} (7-day averages); dashed line is the baseline")
    lines = alt.Chart(cmp).mark_line(strokeWidth=1.8).encode(
        x=alt.X("date:T", title=None), y=alt.Y("R1:Q", title=None),
        color=alt.Color("series:N", scale=alt.Scale(domain=names, range=[LIGHT, SALMON])),
        tooltip=["series:N", alt.Tooltip("date:T"), alt.Tooltip("R1:Q", format=".2f")])
    base_rule = alt.Chart(pd.DataFrame({"y": [mods["baseline"]]})).mark_rule(
        color=GREY, strokeDash=[4, 3]).encode(y="y:Q")
    chart(lines + base_rule, height=300)
    st.markdown('<p class="muted">On 2025-26 no model beats a constant guess (the training mean). The models '
                'learned from one long crisis and kept expecting it after traffic settled at a new low, so '
                'use the forecast as context and the news alert and traffic as the main signals.</p>',
                unsafe_allow_html=True)

    with st.expander("What drives today's forecast"):
        contrib = M.contributions(mods["ridge"], row)
        groups = {"bem": "Bab el-Mandeb traffic", "suez": "Suez traffic", "cape_n": "Cape traffic",
                  "cape_ma": "Cape traffic", "cape_ratio": "Cape traffic", "drop": "Drop vs normal",
                  "transit": "Drop vs normal", "cape_uplift": "Cape rerouting", "news": "News"}
        g = contrib.groupby(lambda f: next((v for k, v in groups.items() if f.startswith(k)), f)).sum()
        g = g.rename("points").rename_axis("driver").reset_index()
        chart(alt.Chart(g).mark_bar(cornerRadius=3, height=22).encode(
            x=alt.X("points:Q", title="R1 points added to an average day"),
            y=alt.Y("driver:N", sort="-x", title=None),
            color=alt.condition(alt.datum.points > 0, alt.value(SALMON), alt.value(LIGHT)),
            tooltip=["driver:N", alt.Tooltip("points:Q", format="+.2f")]), height=220)
        st.caption("Ridge model (Linear SVR's forecasts correlate 0.99 with it).")

    with st.expander("Retrain with your own parameters"):
        r1c, r2c, r3c = st.columns(3)
        t_end = r1c.date_input("Train on days up to", value=C.TRAIN_END.date(),
                               min_value=pd.Timestamp("2021-01-01").date(),
                               max_value=(last - pd.Timedelta(days=60)).date())
        alpha = r2c.select_slider("Ridge alpha", [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], value=10.0)
        svr_c = r3c.select_slider("SVR C", [0.01, 0.1, 1.0, 10.0], value=1.0)
        if st.button("Retrain and compare"):
            cm = custom_models(df, f"{len(df)}-{df.index.max()}", pd.Timestamp(t_end), alpha, svr_c)
            after = pd.Timestamp(t_end) + pd.Timedelta(days=C.HORIZON + 1)
            res = M.evaluate(M.predict(cm, df)[["ridge", "svr", "baseline"]], df, after)
            st.dataframe(res.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}"}),
                         use_container_width=True)
            st.caption(f"Errors on {int(res['days'].iloc[0])} days after {after:%d %b %Y}. Phase 2 chose "
                       "alpha = 10 and C = 1 by 5-fold time-series cross-validation on 2019-2024.")

# ======================================================================== About
else:
    header("About", "Who this is for, what the numbers mean, and how to use your own data.")
    st.markdown(f"""
**For** shipping and supply-chain analysts deciding whether to plan for Red Sea disruption,
where rerouting around the Cape of Good Hope adds weeks to a voyage.

**R1 (0-10)** is built only from IMF PortWatch ship counts. It rises when Bab el-Mandeb and Suez
traffic falls below its trailing 1-year average and when Cape of Good Hope traffic rises above its
own. 0-2 normal, 2-4 elevated, above 4 severe; the March 2024 peak was 6.9.

**The forecast** is R1 seven days ahead from the Phase 2 Ridge and Linear SVR models
({meta['train_rows']:,} training days, 2019-2024). On 2025-26 both were less accurate than a
constant guess, so treat it as context.

**The news alert** is a monthly-refitted Isolation Forest over four GDELT news series. It turns on
when news is unusual on several days of a week. The only long alert (136 days, from 1 Nov 2023)
started 56 days before R1 rose above 2; every false alarm lasted 14 days or less. A long alert is
the signal to act on.

**Your data.** Open *Your data* in the sidebar and upload the daily chokepoint CSV from
portwatch.imf.org (all chokepoints are fine). News is optional; templates are in the same panel.
Keep *Add to bundled history* ticked unless your file covers at least a year.

**Limits.** One major crisis in the data, so the alert's lead time comes from one case.
R1 measures traffic, not cost or delay.
""")
