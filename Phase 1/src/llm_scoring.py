"""R2: blind LLM risk scoring on a 100-day sample (bonus material, never in the target).

The model sees a generated news digest and nothing else: no R1, no transit
volumes, no previous score, and no calendar date. The date is withheld because
a model that recognises "February 2024" can answer from its own knowledge of the
Red Sea crisis instead of reading the digest, which would break the claim that
R2 is derived from the news signal alone.

Workflow
    python -m src.pipeline               # writes data/processed/llm_digests.csv (deterministic)
    python -m src.llm_scoring --score    # scores uncached days (OPENROUTER_API_KEY or ANTHROPIC_API_KEY)
    python -m src.pipeline               # analyse(): agreement figures and tables

Every response is cached in data/processed/llm_scores.csv, keyed by date,
prompt version and model, with the raw response text next to the parsed score.
The CSV is committed so the reported numbers are frozen. Requests use
temperature=0 (Claude Haiku 4.5 still accepts it), but the committed cache is
what guarantees the reported numbers do not move.
"""
import argparse
import json
import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .utils import CP_COLORS, INK_2, MUTED, Metrics, get_logger, save_fig, save_table

log = get_logger()

DIGESTS_CSV = config.DATA_PROCESSED / "llm_digests.csv"
OPENROUTER_BASE_URL = "https://openrouter.ai/api"

SYSTEM_PROMPT = """You assess maritime shipping disruption risk for the Red Sea corridor \
(Bab el-Mandeb Strait, Gulf of Aden, Suez Canal approaches). You will receive one day's \
summary of machine-coded news events located in Yemen, Eritrea, Djibouti and Somalia, events \
anywhere that involve Yemeni actors, and events located on the corridor's waterways. \
Each count is followed by its ratio to the average of the previous 90 days, because this \
region always generates conflict news: what matters is whether today is unusual for it. \
Rate how likely it is that commercial shipping through the corridor is being, or is about to be, \
disrupted, on a scale from 0 (no disruption risk) to 10 (severe disruption, traffic diverting \
away from the corridor). Use the whole scale: an ordinary day for this region should score low. \
Judge only from the summary provided. Give a one-sentence justification."""

# Daily counts that get a "x N vs previous 90 days" ratio in the digest
BASELINE_DAYS = 90
RATIO_COLS = {"events": "news_events", "articles": "news_articles", "material": "news_material_conflict",
              "maritime": "news_maritime_events", "abroad": "news_yemen_abroad_events"}

SCHEMA = {
    "type": "object",
    "properties": {
        "risk": {"type": "integer", "description": "0-10 disruption risk rating"},
        "justification": {"type": "string", "description": "one sentence"},
    },
    "required": ["risk", "justification"],
    "additionalProperties": False,
}


# ------------------------------------------------------------------ sample + digests
def sample_days(r1: pd.Series, exclude=(), n: int = config.LLM_SAMPLE_SIZE,
                seed: int = config.LLM_SAMPLE_SEED):
    """Stratified sample: n/10 days from each R1 decile, skipping ``exclude``.

    A simple random sample would be ~80% near-zero days and could not measure
    agreement at the high end. Stratifying uses R1 only to choose days; the
    model never sees it. GDELT outage days are excluded: their digest would
    describe a broken feed, not the news.
    """
    s = r1.dropna()
    s = s[~s.index.isin(exclude)]
    deciles = pd.qcut(s.rank(method="first"), 10, labels=False)
    rng = np.random.default_rng(seed)
    picks = [rng.choice(s.index[deciles == d], size=n // 10, replace=False) for d in range(10)]
    return pd.DatetimeIndex(sorted(np.concatenate(picks)))


def _baseline_ratios(daily: pd.DataFrame) -> pd.DataFrame:
    """Each count divided by its mean over the previous BASELINE_DAYS days (today excluded).

    Uses news only, from before the day being scored, so the digest stays blind
    to transits and to R1.
    """
    counts = daily[list(RATIO_COLS.values())].astype("float64")
    base = counts.rolling(BASELINE_DAYS, min_periods=30).mean().shift(1)
    ratios = counts / base.where(base > 0)
    ratios.columns = list(RATIO_COLS)
    return ratios


def build_digests(events: pd.DataFrame, days: pd.DatetimeIndex, daily: pd.DataFrame) -> pd.DataFrame:
    """One plain-text digest per sampled day, from cleaned (post-C6) event-level GDELT.

    ``daily`` is the merged daily frame; it supplies the trailing baselines.
    """
    ratios = _baseline_ratios(daily)
    rows = []
    for day in days:
        r = ratios.loc[day]
        x = lambda k: f" ({r[k]:.1f}x the 90-day average)" if pd.notna(r[k]) else ""
        ev = events[events["date"] == day]
        if ev.empty:
            text = "No news events were recorded for the region on this day."
        else:
            material = ev[ev["QuadClass"] == 4]
            fam = ev["family"].astype(str).value_counts()
            actors = pd.concat([ev["Actor1CountryCode"], ev["Actor2CountryCode"]]).dropna().astype(str)
            actors = actors.value_counts().head(3)
            geo = ev["action_iso3"].astype(str).value_counts().head(6)
            maritime, abroad = int(ev["geo_water"].sum()), int(ev["yemen_abroad"].sum())
            outlets = ev["source_domain"].nunique() if "source_domain" in ev else int(ev["NumSources"].sum())
            text = "\n".join([
                f"{int(ev['NumArticles'].sum()):,} articles{x('articles')} across {outlets:,} distinct "
                f"outlets; {len(ev):,} coded events{x('events')}.",
                f"Material conflict events: {len(material):,}{x('material')} | mean Goldstein "
                f"{ev['GoldsteinScale'].mean():.1f} | mean tone {ev['AvgTone'].mean():.1f}",
                f"Events on Red Sea / Gulf of Aden / Suez waterways: {maritime:,}{x('maritime')}",
                f"Events with Yemeni actors outside Yemen: {abroad:,}{x('abroad')}",
                "Top event categories: " + ", ".join(f"{k} ({v})" for k, v in fam.head(3).items()),
                "Event locations: " + ", ".join(f"{k} ({v})" for k, v in geo.items()),
                "Top actor countries: " + (", ".join(actors.index) if len(actors) else "none coded"),
            ])
        rows.append({"date": day.date(), "digest": text})
    return pd.DataFrame(rows)


def write_digests(events: pd.DataFrame, r1: pd.Series, m: Metrics, daily: pd.DataFrame,
                  exclude=()) -> pd.DataFrame:
    digests = build_digests(events, sample_days(r1, exclude), daily)
    digests.to_csv(DIGESTS_CSV, index=False)
    m.log("R2", digests_written=len(digests), sample_design="10 days per R1 decile",
          sample_seed=config.LLM_SAMPLE_SEED)
    log.info("R2: %d digests written to %s", len(digests), DIGESTS_CSV.name)
    return digests


# ------------------------------------------------------------------ scoring (paid, cached)
def _load_cache() -> pd.DataFrame:
    if config.LLM_SCORES_CSV.exists():
        return pd.read_csv(config.LLM_SCORES_CSV, dtype={"date": str})
    return pd.DataFrame(columns=["date", "prompt_version", "model_requested"])


def _client():
    """Anthropic SDK client and provider name.

    With OPENROUTER_API_KEY set, requests go through OpenRouter's
    Anthropic-compatible endpoint; otherwise straight to the Anthropic API
    (ANTHROPIC_API_KEY or an `ant auth login` profile).
    """
    import anthropic
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return anthropic.Anthropic(base_url=OPENROUTER_BASE_URL, auth_token=key, api_key=None), "openrouter"
    return anthropic.Anthropic(), "anthropic"


def score_one(client, provider: str, digest: str) -> dict:
    """One blind rating, structured as {"risk", "justification"} JSON.

    A refusal or truncated answer is recorded as such (stop_reason, no score)
    rather than retried, so every call that was made stays in the cache.
    """
    resp = client.messages.create(
        model=config.LLM_MODEL_OPENROUTER if provider == "openrouter" else config.LLM_MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": digest}],
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        # SDK 1.x dropped the temperature argument (newer models reject it);
        # Haiku 4.5 still accepts it on the wire.
        extra_body={"temperature": 0},
    )
    raw = next((b.text for b in resp.content if b.type == "text"), "")
    risk, why = np.nan, ""
    if resp.stop_reason == "end_turn" and raw:
        parsed = json.loads(raw)
        risk, why = parsed["risk"], parsed["justification"]
    return {"model_served": resp.model, "stop_reason": resp.stop_reason, "r2": risk,
            "justification": why, "raw_response": raw,
            "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}


def score_all():
    """Score every digest not yet cached for this prompt version and model."""
    import anthropic
    digests = pd.read_csv(DIGESTS_CSV, dtype={"date": str})
    cache = _load_cache()
    done = set(cache.loc[(cache["prompt_version"] == config.LLM_PROMPT_VERSION)
                         & (cache["model_requested"] == config.LLM_MODEL), "date"])
    todo = digests[~digests["date"].isin(done)]
    log.info("R2: %d digests, %d cached, %d to score with %s", len(digests), len(done), len(todo),
             config.LLM_MODEL)
    client, provider = _client()
    for row in todo.itertuples():
        try:
            out = score_one(client, provider, row.digest)
        except anthropic.RateLimitError:
            log.warning("R2: rate limited; stopping, rerun to resume")
            break
        except anthropic.APIStatusError as e:
            log.error("R2: %s on %s: %s", e.status_code, row.date, e.message)
            continue
        rec = {"date": row.date, "prompt_version": config.LLM_PROMPT_VERSION,
               "model_requested": config.LLM_MODEL, "provider": provider, **out,
               "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        cache = pd.concat([cache, pd.DataFrame([rec])], ignore_index=True)
        cache.to_csv(config.LLM_SCORES_CSV, index=False)      # write after every call: resumable
        log.info("R2 %s -> %s", row.date, out["r2"])


# ------------------------------------------------------------------ agreement analysis
def analyse(r1: pd.Series, m: Metrics):
    """Agreement between R1 (physical) and R2 (news-only LLM). Skipped if nothing is cached."""
    if not config.LLM_SCORES_CSV.exists():
        log.info("R2: no cached LLM scores, bonus analysis skipped")
        return
    sc = _load_cache()
    sc = sc[(sc["prompt_version"] == config.LLM_PROMPT_VERSION) & (sc["model_requested"] == config.LLM_MODEL)]
    sc = sc.dropna(subset=["r2"]).assign(date=lambda d: pd.to_datetime(d["date"]))
    df = sc.set_index("date").join(r1.rename("r1"), how="inner")
    if len(df) < 10:
        log.warning("R2: only %d scored days, analysis skipped", len(df))
        return

    pear, spear = stats.pearsonr(df["r1"], df["r2"]), stats.spearmanr(df["r1"], df["r2"])
    df["gap"] = df["r2"] - df["r1"]
    worst = df.reindex(df["gap"].abs().sort_values(ascending=False).index).head(5)
    save_table(worst[["r1", "r2", "gap", "justification"]], "B02_largest_disagreements")
    save_table(df[["r1", "r2", "gap", "model_served", "justification"]], "B02_r1_vs_r2")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.scatter(df["r1"], df["r2"], s=28, color=CP_COLORS["bem"], edgecolor="white", lw=0.8, zorder=3)
    a1.plot([0, 10], [0, 10], color=MUTED, ls="--", lw=0.8)
    for i, (d, r) in enumerate(worst.iterrows()):          # stagger: several share one point
        a1.annotate(d.strftime("%Y-%m-%d"), (r["r1"], r["r2"]), xytext=(40, 22 - 11 * i),
                    textcoords="offset points", fontsize=7, color=INK_2,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.5})
    a1.set(xlim=(-0.3, 10.3), ylim=(-0.3, 10.3), xlabel="R1 (physical index)", ylabel="R2 (blind LLM)")
    a1.set_title(f"R1 vs R2 on {len(df)} days: Pearson {pear.statistic:.2f}, Spearman {spear.statistic:.2f}")
    bins = np.arange(-0.5, 11, 1)
    a2.hist(df["r1"], bins=bins, color=CP_COLORS["bem"], alpha=0.5, label="R1", lw=0)
    a2.hist(df["r2"], bins=bins, color=INK_2, alpha=0.5, label="R2", lw=0)
    a2.set(xlabel="score", ylabel="days")
    a2.legend()
    a2.set_title("Score distributions (R2 variance compression)")
    fig.tight_layout()
    save_fig(fig, "B01_r1_vs_r2")

    m.log("R2", n_scored=len(df), pearson=pear.statistic, pearson_p=pear.pvalue,
          spearman=spear.statistic, spearman_p=spear.pvalue, r1_std=df["r1"].std(),
          r2_std=df["r2"].std(), r2_value_counts=df["r2"].value_counts().sort_index(),
          models_served=df["model_served"].value_counts(),
          largest_disagreements=[{"date": d.strftime("%Y-%m-%d"), "r1": r["r1"], "r2": r["r2"],
                                  "justification": r["justification"]} for d, r in worst.iterrows()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Blind LLM scoring (R2)")
    ap.add_argument("--score", action="store_true", help="score uncached digests (paid API calls)")
    if ap.parse_args().score:
        score_all()
    else:
        ap.print_help()
