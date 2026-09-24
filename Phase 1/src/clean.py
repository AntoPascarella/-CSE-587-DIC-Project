"""The ten cleaning operations, C1-C10, one function per operation.

Each function takes the frame(s) it cleans plus the shared ``Metrics`` store,
records its measured effect (rows touched, memory, counts), and returns the
cleaned frame. ``run_cleaning`` chains them.

Execution order follows the numbering with two exceptions, both forced by the
data: C8 runs before C7 so the calendar reindex never has to invent values for
columns that are about to be dropped (year, ObjectId, ...), and the news half of
C7 runs after C9 because missing *news days* only exist once events have been
aggregated to days.
"""
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from . import config
from .utils import Metrics, get_logger, mem_mib

log = get_logger()

GDELT_STR_COLS = ["EventCode", "EventRootCode", "ActionGeo_CountryCode",
                  "Actor1CountryCode", "Actor2CountryCode"]
GDELT_COUNT_COLS = ["NumMentions", "NumSources", "NumArticles"]


# --------------------------------------------------------------------- C1
def c1_sort_and_parse_dates(pw: pd.DataFrame, gd: pd.DataFrame, m: Metrics):
    """C1. Parse both date formats to day-grain datetime64 and sort ascending.

    PortWatch ships ``YYYY/MM/DD`` strings and is NOT sorted by date, which
    would silently corrupt every trailing rolling window. GDELT ships
    ``SQLDATE`` as an integer ``YYYYMMDD``.
    """
    pw = pw.copy()
    pw["date"] = pd.to_datetime(pw["date"], format="%Y/%m/%d")
    # How unsorted is the source? Count rows whose date is earlier than the row before.
    pw_backsteps = int((pw["date"].diff().dt.days < 0).sum())
    pw_sorted_before = bool(pw["date"].is_monotonic_increasing)
    pw = pw.sort_values(["date", "portid"], kind="stable").reset_index(drop=True)

    gd = gd.copy()
    gd["date"] = pd.to_datetime(gd["SQLDATE"].astype("string"), format="%Y%m%d", errors="coerce")
    gd_bad_dates = int(gd["date"].isna().sum())
    gd = gd.dropna(subset=["date"])
    gd_sorted_before = bool(gd["date"].is_monotonic_increasing)
    gd = gd.sort_values(["date", "GLOBALEVENTID"], kind="stable").reset_index(drop=True)

    m.log("C1", portwatch_sorted_before=pw_sorted_before, portwatch_date_backsteps=pw_backsteps,
          gdelt_sorted_before=gd_sorted_before, gdelt_unparseable_dates_dropped=gd_bad_dates)
    log.info("C1 sort/parse: PortWatch sorted=%s (%d backward steps), GDELT unparseable=%d",
             pw_sorted_before, pw_backsteps, gd_bad_dates)
    return pw, gd


# --------------------------------------------------------------------- C2
def c2_scope_filter(pw: pd.DataFrame, gd: pd.DataFrame, m: Metrics):
    """C2. Keep the three chokepoints and the 2019-01-01..2026-09-13 window.

    GDELT is already reduced in-query by region and by _PARTITIONTIME, which in
    this table is keyed on the event date. Both rules are re-checked here so the
    local pipeline does not depend on the query being right.
    """
    in_window = lambda d: d.between(config.START_DATE, config.END_DATE)

    n0 = len(pw)
    pw = pw[pw["portid"].isin(config.CHOKEPOINTS) & in_window(pw["date"])].reset_index(drop=True)

    g0 = len(gd)
    geo = gd["ActionGeo_CountryCode"].astype("string").str.strip()
    yemeni = (gd["Actor1CountryCode"].astype("string").str.strip() == "YEM") \
        | (gd["Actor2CountryCode"].astype("string").str.strip() == "YEM")
    in_region = (geo.isin(config.LITTORAL_FIPS).fillna(False) | yemeni.fillna(False)
                 | gd["actor_houthi"].fillna(False).astype(bool)
                 | gd["geo_water"].fillna(False).astype(bool))
    out_of_window = int((~in_window(gd["date"])).sum())
    out_of_region = int((~in_region).sum())
    gd = gd[in_window(gd["date"]) & in_region].reset_index(drop=True)

    m.log("C2", portwatch_rows_removed=n0 - len(pw), gdelt_rows_removed=g0 - len(gd),
          gdelt_out_of_window=out_of_window, gdelt_out_of_region=out_of_region,
          gdelt_rows_after=len(gd))
    log.info("C2 scope: PortWatch -%d rows, GDELT -%d rows (%d outside event window)",
             n0 - len(pw), g0 - len(gd), out_of_window)
    return pw, gd


# --------------------------------------------------------------------- C3
def c3_deduplicate(pw: pd.DataFrame, gd: pd.DataFrame, m: Metrics):
    """C3. Drop duplicate (date, portid) rows and duplicate GLOBALEVENTIDs."""
    n0, g0 = len(pw), len(gd)
    pw = pw.drop_duplicates(subset=["date", "portid"], keep="first").reset_index(drop=True)
    gd = gd.drop_duplicates(subset=["GLOBALEVENTID"], keep="first").reset_index(drop=True)
    m.log("C3", portwatch_duplicates_removed=n0 - len(pw), gdelt_duplicates_removed=g0 - len(gd))
    log.info("C3 dedup: PortWatch -%d, GDELT -%d", n0 - len(pw), g0 - len(gd))
    return pw, gd


# --------------------------------------------------------------------- C4
def _safe_cast(s: pd.Series, dtype) -> pd.Series:
    """Cast an integer column down, refusing if any value would overflow."""
    info = np.iinfo(dtype)
    if s.min() < info.min or s.max() > info.max:
        raise OverflowError(f"{s.name}: range [{s.min()}, {s.max()}] does not fit {dtype}")
    return s.astype(dtype)


def c4_cast_types(pw: pd.DataFrame, gd: pd.DataFrame, m: Metrics, pw_raw_mib: float):
    """C4. Right-size dtypes: int16 counts, int32 capacities, categories, float32.

    ``pw_raw_mib`` is the footprint of the frame exactly as loaded (date still a
    string), so the reported reduction covers C1's date parse plus this step.
    """
    pw_before, gd_before = mem_mib(pw), mem_mib(gd)

    pw = pw.copy()
    for c in config.COUNT_COLS:                       # max observed n_total = 216
        pw[c] = _safe_cast(pw[c], np.int16)
    for c in config.CAPACITY_COLS:                    # max observed capacity = 11,292,704
        pw[c] = _safe_cast(pw[c], np.int32)
    pw["year"] = _safe_cast(pw["year"], np.int16)
    pw["month"] = _safe_cast(pw["month"], np.int8)
    pw["day"] = _safe_cast(pw["day"], np.int8)
    pw["ObjectId"] = _safe_cast(pw["ObjectId"], np.int32)
    pw["portid"] = pw["portid"].astype("category")
    pw["portname"] = pw["portname"].astype("category")

    gd = gd.copy()
    gd["GLOBALEVENTID"] = gd["GLOBALEVENTID"].astype("int64")
    gd["QuadClass"] = gd["QuadClass"].astype("Int8")
    for c in GDELT_COUNT_COLS:
        gd[c] = gd[c].astype("Int32")
    gd["GoldsteinScale"] = gd["GoldsteinScale"].astype("float32")
    gd["AvgTone"] = gd["AvgTone"].astype("float32")
    for c in ["geo_water", "actor_houthi"]:            # BigQuery BOOL -> 1-byte bool
        gd[c] = gd[c].fillna(False).astype(bool)
    for c in GDELT_STR_COLS + ["source_host"]:
        if c in gd:
            gd[c] = gd[c].astype("category")
    gd = gd.drop(columns=["SQLDATE"])                 # fully replaced by `date` in C1

    pw_after, gd_after = mem_mib(pw), mem_mib(gd)
    m.log("C4", portwatch_raw_mib=pw_raw_mib, portwatch_before_mib=pw_before,
          portwatch_after_mib=pw_after,
          portwatch_reduction_vs_raw_pct=100 * (1 - pw_after / pw_raw_mib),
          portwatch_reduction_this_step_pct=100 * (1 - pw_after / pw_before),
          gdelt_before_mib=gd_before, gdelt_after_mib=gd_after,
          gdelt_reduction_pct=100 * (1 - gd_after / gd_before) if gd_before else None)
    log.info("C4 types: PortWatch %.2f MiB raw -> %.2f MiB (%.0f%%), GDELT %.1f -> %.1f MiB",
             pw_raw_mib, pw_after, 100 * (1 - pw_after / pw_raw_mib), gd_before, gd_after)
    return pw, gd


# --------------------------------------------------------------------- C5
def _normalise_host(host) -> str | float:
    """Outlet host, lower-case, trimmed, without a leading www. or port."""
    if not isinstance(host, str) or not host.strip():
        return np.nan
    host = host.strip().lower()
    if "://" in host:                                  # a full URL slipped through
        host = urlsplit(host).netloc
    host = host.split(":")[0]
    return host[4:] if host.startswith("www.") else (host or np.nan)


def c5_standardise_categories(pw: pd.DataFrame, gd: pd.DataFrame, m: Metrics):
    """C5. Trim codes, map FIPS 10-4 -> ISO-3, group CAMEO roots into families,
    normalise port names to short chokepoint keys.

    Actor1/2CountryCode are CAMEO actor codes, which are already ISO-3 style
    (YEM, SAU, USA); only the geographic ActionGeo field uses FIPS.
    """
    # --- PortWatch: port names -> short keys, checked 1:1 against portid
    pw = pw.copy()
    names = pw["portname"].astype(str).str.strip()
    pairs = pd.Series(list(zip(pw["portid"].astype(str), names))).drop_duplicates()
    if pairs.str[0].duplicated().any():
        raise ValueError("portname is not 1:1 with portid")
    pw["portname"] = names.astype("category")
    pw["cp"] = pw["portid"].astype(str).map(config.CHOKEPOINTS).astype("category")

    # --- GDELT: whitespace and empty strings -> missing
    gd = gd.copy()
    blanks = {}
    for c in GDELT_STR_COLS:
        s = gd[c].astype("string").str.strip().str.upper()
        blanks[c] = int((s == "").sum() + s.isna().sum())
        gd[c] = s.replace("", pd.NA)

    gd["action_iso3"] = (gd["ActionGeo_CountryCode"].map(config.FIPS_TO_ISO3)
                         .fillna("OTH").astype("category"))

    # CAMEO root codes are two-digit strings; re-pad in case a leading zero was lost.
    root = gd["EventRootCode"].str.zfill(2)
    gd["EventRootCode"] = root.astype("category")
    gd["family"] = root.map(config.CAMEO_FAMILIES).fillna("unknown").astype("category")
    unknown_family = int((gd["family"] == "unknown").sum())

    for c in ["EventCode", "ActionGeo_CountryCode", "Actor1CountryCode", "Actor2CountryCode"]:
        gd[c] = gd[c].astype("category")

    # Yemeni actor located outside Yemen: the proxy for the Houthi campaign abroad
    # (strikes on Israel, clashes with US/UK forces, attacks at sea). GDELT has no
    # Houthi actor code; the Houthis are coded as generic Yemeni actors.
    yem_actor = (gd["Actor1CountryCode"] == "YEM") | (gd["Actor2CountryCode"] == "YEM")
    gd["yemen_abroad"] = (yem_actor.fillna(False) & (gd["action_iso3"] != "YEM")).astype(bool)

    if "source_host" in gd:
        raw_hosts = gd["source_host"].nunique()
        gd["source_domain"] = gd["source_host"].map(_normalise_host).astype("category")
        gd = gd.drop(columns=["source_host"])
        m.log("C5", source_hosts_raw=int(raw_hosts))

    m.log("C5", blank_or_missing_codes=blanks, unmapped_cameo_root=unknown_family,
          family_counts=gd["family"].value_counts(),
          country_counts=gd["action_iso3"].value_counts(),
          distinct_source_domains=int(gd["source_domain"].nunique()) if "source_domain" in gd else None)
    log.info("C5 categories: %d unmapped CAMEO roots; families %s",
             unknown_family, gd["family"].value_counts().to_dict())
    return pw, gd


# --------------------------------------------------------------------- C6
def _nonzero_range(d: pd.Series) -> list:
    """[min, max] of the non-zero differences, or [] when everything reconciles."""
    nz = d[d != 0]
    return [int(nz.min()), int(nz.max())] if len(nz) else []


def c6_integrity(pw: pd.DataFrame, gd: pd.DataFrame, m: Metrics):
    """C6. Logical integrity and range enforcement.

    PortWatch: clip negatives, verify vessel-count aggregates, reconcile the
    capacity aggregates (which fail by 1-4 tonnes of per-column rounding).
    GDELT: constrain AvgTone to [-100, 100] and Goldstein to [-10, 10], drop
    events reporting fewer mentions than sources.
    """
    pw = pw.copy()
    num = config.COUNT_COLS + config.CAPACITY_COLS
    negatives = int((pw[num] < 0).sum().sum())
    pw[num] = pw[num].clip(lower=0)

    n_comp = pw[[f"n_{t}" for t in config.VESSEL_TYPES]].sum(axis=1)
    ncargo_comp = pw[[f"n_{t}" for t in config.CARGO_TYPES]].sum(axis=1)
    cap_comp5 = pw[[f"capacity_{t}" for t in config.VESSEL_TYPES]].sum(axis=1).astype("int64")
    capcargo_comp = pw[[f"capacity_{t}" for t in config.CARGO_TYPES]].sum(axis=1).astype("int64")
    cap_ct = pw["capacity_cargo"].astype("int64") + pw["capacity_tanker"]

    d_cap5 = pw["capacity"].astype("int64") - cap_comp5
    d_capct = pw["capacity"].astype("int64") - cap_ct
    d_capcargo = pw["capacity_cargo"].astype("int64") - capcargo_comp
    rel_err = (d_cap5.abs() / pw["capacity"].where(pw["capacity"] > 0)).max()

    # Rebuild aggregates bottom-up so the frame is internally consistent.
    pw["capacity_cargo"] = capcargo_comp.astype(np.int32)
    pw["capacity"] = cap_comp5.astype(np.int32)

    gd = gd.copy()
    g0 = len(gd)
    tone_out = int((gd["AvgTone"].abs() > 100).sum())
    gd["AvgTone"] = gd["AvgTone"].clip(-100, 100)
    gold_out = int((gd["GoldsteinScale"].abs() > 10).sum())
    gd["GoldsteinScale"] = gd["GoldsteinScale"].clip(-10, 10)
    quad_bad = int((~gd["QuadClass"].isin([1, 2, 3, 4])).sum())
    missing_counts = int(gd[GDELT_COUNT_COLS].isna().any(axis=1).sum())
    bad = (gd["NumMentions"] < gd["NumSources"]).fillna(True) | gd[GDELT_COUNT_COLS].isna().any(axis=1) \
        | ~gd["QuadClass"].isin([1, 2, 3, 4])
    mentions_lt_sources = int((gd["NumMentions"] < gd["NumSources"]).fillna(False).sum())
    gd = gd[~bad].reset_index(drop=True)

    m.log("C6", portwatch_negative_values_clipped=negatives,
          n_total_mismatch=int((pw["n_total"] != n_comp).sum()),
          n_cargo_mismatch=int((pw["n_cargo"] != ncargo_comp).sum()),
          capacity_vs_five_components_mismatch=int((d_cap5 != 0).sum()),
          capacity_vs_cargo_plus_tanker_mismatch=int((d_capct != 0).sum()),
          capacity_cargo_vs_four_components_mismatch=int((d_capcargo != 0).sum()),
          capacity_diff_range_tonnes=_nonzero_range(d_cap5),
          capacity_cargo_diff_range_tonnes=_nonzero_range(d_capcargo),
          capacity_max_relative_error=float(rel_err),
          gdelt_tone_out_of_range=tone_out, gdelt_goldstein_out_of_range=gold_out,
          gdelt_bad_quadclass=quad_bad, gdelt_missing_counts=missing_counts,
          gdelt_mentions_lt_sources=mentions_lt_sources, gdelt_rows_dropped=g0 - len(gd))
    log.info("C6 integrity: capacity != sum(5) on %d rows, capacity_cargo != sum(4) on %d rows; "
             "GDELT dropped %d rows (%d mentions<sources)",
             int((d_cap5 != 0).sum()), int((d_capcargo != 0).sum()), g0 - len(gd), mentions_lt_sources)
    return pw, gd


# --------------------------------------------------------------------- C7
def c7_reindex_portwatch(pw: pd.DataFrame, m: Metrics) -> pd.DataFrame:
    """C7 (shipping half). Reindex each chokepoint onto the continuous calendar.

    Gaps would be filled by linear interpolation between the surrounding
    observed days (interior gaps only, never extrapolated past the ends) and
    flagged ``imputed=1``.
    """
    calendar = pd.date_range(config.START_DATE, config.END_DATE, freq="D")
    num = [c for c in pw.columns if c.startswith(("n_", "capacity"))]
    parts, gaps = [], {}
    for cp, g in pw.groupby("cp", observed=True):
        portid = g["portid"].iloc[0]
        g = g.set_index("date").reindex(calendar)
        missing = g["n_total"].isna()
        gaps[cp] = int(missing.sum())
        # Edge gaps cannot be interpolated; carry the nearest observed day instead.
        g[num] = (g[num].astype("float64")
                  .interpolate(method="linear", limit_area="inside").ffill().bfill())
        g[num] = g[num].round().astype(pw[num].dtypes.to_dict())
        g["portid"] = portid
        g["cp"] = cp
        g["imputed"] = missing.astype(np.int8)
        parts.append(g.rename_axis("date").reset_index())
    out = pd.concat(parts, ignore_index=True)
    out["cp"] = out["cp"].astype("category")
    out["portid"] = out["portid"].astype("category")
    m.log("C7", calendar_days=len(calendar), shipping_days_imputed=gaps)
    log.info("C7 calendar: %d days; shipping gaps imputed %s", len(calendar), gaps)
    return out


def c7_reindex_news(daily: pd.DataFrame, m: Metrics) -> pd.DataFrame:
    """C7 (news half). Reindex onto the calendar and repair GDELT feed outages.

    A day whose event count falls below NEWS_OUTAGE_RATIO of the trailing
    NEWS_OUTAGE_WINDOW-day median is a feed outage, not a quiet news day: the
    region averages ~670 events a day, so 0-13 events means the feed was down.
    Filling those days with 0 would read as calm. Their features are instead
    imputed with each feature's trailing 28-day median over valid days (past
    data only) and flagged ``news_outage=1``. Any remaining day without events
    is filled with 0 and flagged ``no_news=1``.
    """
    calendar = pd.date_range(config.START_DATE, config.END_DATE, freq="D")
    daily = daily.reindex(calendar)
    no_events = daily["news_events"].isna()

    counts = daily["news_events"].fillna(0)
    # The long window keeps a multi-week outage from dragging its own reference down.
    ref = counts.rolling(config.NEWS_OUTAGE_WINDOW, min_periods=28).median().shift(1)
    outage = (counts < config.NEWS_OUTAGE_RATIO * ref).fillna(False)

    daily.loc[outage] = np.nan
    fill = daily.rolling(28, min_periods=7).median()          # trailing, skips NaN days
    daily.loc[outage] = fill.loc[outage]
    daily = daily.fillna(0)
    daily["no_news"] = (no_events & ~outage).astype(np.int8)
    daily["news_outage"] = outage.astype(np.int8)
    daily.index.name = "date"

    runs = _date_runs(daily.index[outage])
    m.log("C7", news_days_without_events=int(no_events.sum()), news_outage_days=int(outage.sum()),
          news_outage_runs=runs, news_days_zero_filled=int(daily["no_news"].sum()))
    log.info("C7 calendar: %d outage days imputed %s, %d zero-filled",
             int(outage.sum()), runs, int(daily["no_news"].sum()))
    return daily


def _date_runs(days: pd.DatetimeIndex) -> list:
    """Collapse a set of days into [start, end] runs of consecutive dates."""
    runs = []
    for d in days:
        if runs and (d - runs[-1][1]).days == 1:
            runs[-1][1] = d
        else:
            runs.append([d, d])
    return [f"{a.date()}..{b.date()}" if a != b else str(a.date()) for a, b in runs]


# --------------------------------------------------------------------- C8
def c8_drop_redundant(pw: pd.DataFrame, m: Metrics) -> pd.DataFrame:
    """C8. Drop columns that carry no information beyond other columns.

    year/month/day reproduce `date` exactly; ObjectId is a source row id;
    portname is 1:1 with portid (checked in C5); n_cargo and capacity_cargo are
    exact sums of their four component columns (checked in C6), i.e. perfectly
    collinear with them. Each claim is re-verified before the drop.
    """
    d = pw["date"]
    assert (pw["year"] == d.dt.year).all() and (pw["month"] == d.dt.month).all() \
        and (pw["day"] == d.dt.day).all(), "year/month/day disagree with date"
    assert (pw["n_cargo"] == pw[[f"n_{t}" for t in config.CARGO_TYPES]].sum(axis=1)).all()
    assert (pw["capacity_cargo"] == pw[[f"capacity_{t}" for t in config.CARGO_TYPES]].sum(axis=1)).all()

    source_cols = [c for c in pw.columns if c != "cp"]         # cp is the C5 working key
    drop = ["year", "month", "day", "ObjectId", "portname", "n_cargo", "capacity_cargo"]
    pw = pw.drop(columns=drop)
    kept = [c for c in source_cols if c not in drop]
    m.log("C8", dropped=drop, columns_before=len(source_cols), columns_after=len(kept))
    log.info("C8 redundant: %d -> %d source columns", len(source_cols), len(kept))
    return pw


# --------------------------------------------------------------------- C9
def c9_aggregate_gdelt(gd: pd.DataFrame, m: Metrics) -> pd.DataFrame:
    """C9. Collapse events to daily news features.

    NumMentions and NumArticles are capped at their training-period 99th
    percentile first: one viral story inflates mention counts for reasons that
    are a media artefact, not a maritime event.
    """
    gd = gd.copy()
    train = gd["date"] <= config.TRAIN_END
    caps = {}
    capped_any = pd.Series(False, index=gd.index)
    for c in ["NumMentions", "NumArticles"]:
        cap = float(gd.loc[train, c].quantile(config.MENTION_CAP_QUANTILE))
        over = gd[c] > cap
        caps[c] = {"cap": cap, "rows_capped": int(over.sum())}
        capped_any |= over
        gd[c] = gd[c].clip(upper=int(cap))
    gd["capped"] = capped_any.astype(np.int8)

    # Goldstein-weighted conflict: each hostile event (Goldstein < 0) contributes
    # its severity times its (capped) mention count. Cooperative events add 0.
    gold = gd["GoldsteinScale"].astype("float64")
    gd["conflict_w"] = (-gold).clip(lower=0) * gd["NumMentions"].astype("float64")
    gd["is_material"] = (gd["QuadClass"] == 4).fillna(False).astype(np.int8)
    # Corridor-specific signals: events on the waterways, and events involving the Houthis.
    for flag, name in [("geo_water", "maritime"), ("yemen_abroad", "yemen_abroad")]:
        gd[f"{name}_n"] = gd[flag].astype(np.int8)
        gd[f"{name}_w"] = gd["conflict_w"].where(gd[flag], 0.0)

    g = gd.groupby("date")
    daily = pd.DataFrame({
        "news_events": g.size(),
        "news_mentions": g["NumMentions"].sum().astype("float64"),
        "news_articles": g["NumArticles"].sum().astype("float64"),
        "news_conflict_score": g["conflict_w"].sum(),
        "news_goldstein_mean": g["GoldsteinScale"].mean().astype("float64"),
        "news_tone_mean": g["AvgTone"].mean().astype("float64"),
        "news_material_conflict": g["is_material"].sum(),
        "news_capped_events": g["capped"].sum(),
        "news_maritime_events": g["maritime_n"].sum(),
        "news_maritime_conflict": g["maritime_w"].sum(),
        "news_yemen_abroad_events": g["yemen_abroad_n"].sum(),
        "news_yemen_abroad_conflict": g["yemen_abroad_w"].sum(),
    })
    if "source_domain" in gd:
        daily["news_sources"] = g["source_domain"].nunique()
    else:                                              # SOURCEURL dropped from the query
        daily["news_sources"] = g["NumSources"].sum().astype("float64")

    fam = pd.crosstab(gd["date"], gd["family"].astype(str))
    for f in config.CAMEO_FAMILY_ORDER:
        daily[f"news_{f}"] = fam[f] if f in fam else 0
    geo = pd.crosstab(gd["date"], gd["action_iso3"].astype(str))
    for iso in config.GEO_FEATURES:
        daily[f"news_geo_{iso.lower()}"] = geo[iso] if iso in geo else 0
    daily["news_geo_other"] = geo.drop(columns=[c for c in config.GEO_FEATURES if c in geo]).sum(axis=1)

    m.log("C9", caps=caps, rows_capped_any=int(capped_any.sum()),
          daily_rows=len(daily), daily_features=list(daily.columns))
    log.info("C9 aggregate: %d events -> %d days x %d features; caps %s",
             len(gd), len(daily), daily.shape[1], {k: v["cap"] for k, v in caps.items()})
    return daily


# --------------------------------------------------------------------- C10
def c10_pivot_and_merge(pw: pd.DataFrame, news: pd.DataFrame, m: Metrics) -> pd.DataFrame:
    """C10. Pivot PortWatch long -> wide (bem_*, suez_*, cape_*) and inner-join news on date."""
    value_cols = [c for c in pw.columns if c not in ("date", "portid", "cp")]
    wide = pw.pivot(index="date", columns="cp", values=value_cols)
    wide.columns = [f"{cp}_{col}" for col, cp in wide.columns]
    order = [f"{cp}_{c}" for cp in config.CHOKEPOINTS.values() for c in value_cols]
    wide = wide[order]

    merged = wide.join(news, how="inner")
    m.log("C10", portwatch_wide_shape=list(wide.shape), news_shape=list(news.shape),
          merged_rows=merged.shape[0], merged_cols=merged.shape[1],
          rows_lost_in_join=len(wide) - len(merged))
    log.info("C10 merge: wide %s + news %s -> %s", wide.shape, news.shape, merged.shape)
    return merged


# --------------------------------------------------------------------- driver
def run_cleaning(pw_raw: pd.DataFrame, gd_raw: pd.DataFrame, m: Metrics):
    """Apply C1-C10. Returns (merged daily frame, cleaned event-level GDELT).

    The event-level frame (after C6) feeds the R2 news digests, which need
    per-event detail that the daily aggregation discards.
    """
    m.log("raw", portwatch_shape=list(pw_raw.shape), gdelt_shape=list(gd_raw.shape))
    pw_raw_mib = mem_mib(pw_raw)
    pw, gd = c1_sort_and_parse_dates(pw_raw, gd_raw, m)
    pw, gd = c2_scope_filter(pw, gd, m)
    pw, gd = c3_deduplicate(pw, gd, m)
    pw, gd = c4_cast_types(pw, gd, m, pw_raw_mib)
    pw, gd = c5_standardise_categories(pw, gd, m)
    pw, gd = c6_integrity(pw, gd, m)
    pw = c8_drop_redundant(pw, m)
    pw = c7_reindex_portwatch(pw, m)
    news = c9_aggregate_gdelt(gd, m)
    news = c7_reindex_news(news, m)
    return c10_pivot_and_merge(pw, news, m), gd
