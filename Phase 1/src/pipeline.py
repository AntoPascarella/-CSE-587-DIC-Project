"""End-to-end Phase 1 pipeline.

    cd "Phase 1"
    python -m src.pipeline                 # ingest -> C1-C10 -> features/R1 -> E1-E10 -> bonus

Runs with no credentials: GDELT comes from the committed Parquet cache and the
LLM scores (bonus) from the committed CSV. Outputs:
    data/processed/daily_merged.parquet      C10 output, 2,813 daily rows
    data/processed/model_ready.parquet       2,627 rows, features at t, R1 at t+7, split column
    data/processed/model_ready_scaled.parquet  same, StandardScaler fit on train only
    Report/figures/E01..E10_*.png            EDA figures
    results/tables/*.csv, results/metrics.json  every number the report cites
"""
import argparse
import sys
from pathlib import Path

from . import clean, config, eda, features, ingest, llm_scoring, risk_index
from .utils import Metrics, get_logger, set_style

log = get_logger()

# Correctness gate: plan Sec. 4.2 values, verified on the real PortWatch file.
VERIFIED_R1_YEARLY = {2019: 0.42, 2020: 0.74, 2021: 0.45, 2022: 0.27,
                      2023: 0.54, 2024: 3.73, 2025: 0.71, 2026: 0.78}
VERIFIED = {"final_rows": 2627, "train_rows": 2013, "test_rows": 614,
            "crisis_peak": 6.89, "crisis_mean": 4.27, "ever_given_peak": 6.50,
            "top12_2024": 10, "top12_2021": 2, "test_max": 3.78, "test_gt1": 171, "test_gt2": 52}


def verify_r1(r1, model_df, m: Metrics) -> bool:
    """Reproduce the verified R1 numbers exactly. Logs every check; returns overall pass."""
    s = r1.dropna()
    yearly = s.groupby(s.index.year).mean().round(2).to_dict()
    crisis = s.loc[config.RED_SEA_CRISIS[0]:config.RED_SEA_CRISIS[1]]
    eg = s.loc[config.EVER_GIVEN[0]:config.EVER_GIVEN[1]]
    top = s.nlargest(12).index.year
    test = model_df.loc[model_df["split"] == "test", "r1"]
    got = {"final_rows": len(model_df), "train_rows": int((model_df["split"] == "train").sum()),
           "test_rows": len(test), "crisis_peak": round(crisis.max(), 2),
           "crisis_mean": round(crisis.mean(), 2), "ever_given_peak": round(eg.max(), 2),
           "top12_2024": int((top == 2024).sum()), "top12_2021": int((top == 2021).sum()),
           "test_max": round(test.max(), 2), "test_gt1": int((test > 1).sum()),
           "test_gt2": int((test > 2).sum())}
    checks = {f"yearly_{y}": (yearly.get(y), v) for y, v in VERIFIED_R1_YEARLY.items()}
    checks.update({k: (got[k], v) for k, v in VERIFIED.items()})
    failed = {k: {"got": g, "expected": e} for k, (g, e) in checks.items() if g != e}
    m.log("r1_gate", passed=not failed, failed=failed, values=got, yearly=yearly,
          test_mean=test.mean(), test_mean_calendar_621=s.loc[config.TEST_START:].mean())
    if failed:
        log.error("R1 correctness gate FAILED: %s", failed)
    else:
        log.info("R1 correctness gate passed (%d checks)", len(checks))
    return not failed


def main(argv=None):
    ap = argparse.ArgumentParser(description="CSE 587 Phase 1 pipeline")
    ap.add_argument("--gdelt-cache", type=Path, default=config.GDELT_CACHE,
                    help="GDELT event-level Parquet (default: the committed v1 cache)")
    ap.add_argument("--skip-eda", action="store_true", help="stop after writing the processed data")
    args = ap.parse_args(argv)

    set_style()
    m = Metrics()

    pw_raw = ingest.load_portwatch()
    if not args.gdelt_cache.exists():
        log.warning("No GDELT cache at %s", args.gdelt_cache)
        try:
            gd_raw = ingest.fetch_gdelt(cache=args.gdelt_cache)
        except Exception as exc:                          # no credentials, no network, ...
            sys.exit(f"GDELT cache missing and BigQuery unavailable ({type(exc).__name__}: {exc}).\n"
                     "Authenticate (gcloud auth application-default login), set GOOGLE_CLOUD_PROJECT, "
                     "then run: python -m src.ingest --fetch")
    else:
        gd_raw = ingest.load_gdelt(args.gdelt_cache)

    merged, events = clean.run_cleaning(pw_raw, gd_raw, m)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(config.MERGED_PARQUET)
    log.info("Wrote %s %s", config.MERGED_PARQUET.name, merged.shape)

    model_df, comp, r1 = features.build_model_frame(merged, m)
    verify_r1(r1, model_df, m)
    model_df.to_parquet(config.MODEL_READY_PARQUET)
    features.scale(model_df, m).to_parquet(config.MODEL_READY_SCALED_PARQUET)
    log.info("Wrote %s and %s", config.MODEL_READY_PARQUET.name, config.MODEL_READY_SCALED_PARQUET.name)
    outage_days = merged.index[merged["news_outage"] == 1]
    llm_scoring.write_digests(events, r1, m, merged, exclude=outage_days)  # R2 inputs; scoring is a separate paid step

    if not args.skip_eda:
        eda.run_all(merged, r1, pw_raw, risk_index.load_events(), m)
        llm_scoring.analyse(r1, m)                        # bonus; skipped if no scores cached

    m.save()
    log.info("Metrics written to %s", config.METRICS_JSON)


if __name__ == "__main__":
    main()
