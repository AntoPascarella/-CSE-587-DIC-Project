# Phase 1: Multimodal Supply Chain Disruption Predictor

Code for CSE 587 Phase 1: acquisition, the ten cleaning operations (C1-C10), the R1
target, and the ten EDA operations (E1-E10). Design decisions are in
`Project_Phase_1_Plan.md`.

## Run

```bash
cd "Phase 1"
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
```

No credentials needed: GDELT is read from `data/raw/gdelt_events_2019_2026_v2.parquet` and
the R2 scores from `data/processed/llm_scores.csv`, both committed. The same steps run one
at a time in `notebooks/phase1_walkthrough.ipynb`.

The pipeline stops with an error if R1 does not reproduce the verified numbers in plan
Sec. 4.2 (yearly means, crisis and Ever Given peaks, row counts).

## Outputs

| Path | Contents |
| :--- | :--- |
| `data/processed/daily_merged.parquet` | C10 output: 2,813 days, PortWatch wide + daily GDELT features |
| `data/processed/model_ready.parquet` | 2,627 rows: features at t, `target_r1_t7`, `split` |
| `data/processed/model_ready_scaled.parquet` | Same, StandardScaler fit on train rows only |
| `data/processed/llm_digests.csv` | R2 inputs: news digests for 100 days (10 per R1 decile) |
| `Report/figures/E01..E10_*.png`, `B01_*.png` | EDA and bonus figures |
| `results/tables/*.csv` | Tables behind every figure |
| `results/metrics.json` | Every number the report cites, keyed by operation |
| `logs/pipeline.log` | Log of the last run (not committed) |

## Rebuilding the caches (credentials required)

GDELT (BigQuery, filtered on `_PARTITIONTIME`; the query is `sql/gdelt_events.sql`):

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=<project-to-bill>
python -m src.ingest --dry-run      # byte estimate, free
python -m src.ingest --fetch        # runs the query (~108 GiB scanned), writes the v2 cache
```

R2 blind LLM scores (Claude Haiku 4.5, paid, about $0.10 for 100 days):

```bash
export OPENROUTER_API_KEY=...       # via OpenRouter; or ANTHROPIC_API_KEY for the Anthropic API
python -m src.llm_scoring --score   # scores uncached digests, resumable
python -m src.pipeline              # re-run to produce the agreement analysis
```

Changing the SQL or the LLM prompt requires bumping `GDELT_VERSION` or
`LLM_PROMPT_VERSION` in `src/config.py`, otherwise stale caches are served.

## Code layout

| Module | Role |
| :--- | :--- |
| `src/config.py` | Paths, date bounds, chokepoint ids, region rule, R1 weights |
| `src/ingest.py` | PortWatch loader, read-through BigQuery cache |
| `src/clean.py` | C1-C10, one function per operation |
| `src/features.py` | Rolling means, news lags, target shift, split, scaling |
| `src/risk_index.py` | R1, E9 known-event check, E10 weight sensitivity |
| `src/eda.py` | E1-E10, each writes its figure, table and metrics |
| `src/llm_scoring.py` | R2 digests, cached blind scoring, agreement analysis |
| `src/pipeline.py` | End-to-end driver and the R1 correctness gate |
