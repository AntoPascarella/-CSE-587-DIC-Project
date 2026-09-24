"""Data acquisition.

* PortWatch: local CSV, read exactly as shipped (no parsing, no sorting), so
  every change is attributable to a numbered cleaning operation.
* GDELT: read-through cache. If the committed Parquet exists it is loaded and
  returned; only when it is missing does the BigQuery query run (credentials
  required). The grader never needs GCP.

CLI:
    python -m src.ingest --dry-run     # byte estimate only, costs nothing
    python -m src.ingest --fetch       # run the query and write the cache
"""
import argparse
import os

import pandas as pd

from . import config
from .utils import get_logger

log = get_logger()

# Refuse to run a query estimated above this many bytes (BigQuery free tier is 1 TiB/month).
MAX_BYTES_BILLED = 300 * 2**30


def load_portwatch(path=config.PORTWATCH_CSV) -> pd.DataFrame:
    """Load the three-chokepoint PortWatch export as shipped.

    The file carries a UTF-8 byte-order mark on the header, hence utf-8-sig.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    log.info("PortWatch loaded: %d rows x %d cols from %s", *df.shape, path.name)
    return df


def _bq_client():
    """BigQuery client billed to an explicitly chosen project.

    GOOGLE_CLOUD_PROJECT must be set: falling back to the gcloud default project
    could silently bill whichever account happens to be active on the machine.
    """
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise RuntimeError("Set GOOGLE_CLOUD_PROJECT to the GCP project the GDELT query should bill.")
    from google.cloud import bigquery   # imported lazily: not needed when the cache exists
    return bigquery.Client(project=project), bigquery


def dry_run(sql_path=config.GDELT_SQL) -> int:
    """Return the bytes the GDELT query would scan. Dry runs are free."""
    client, bigquery = _bq_client()
    job = client.query(
        sql_path.read_text(),
        job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False),
    )
    n = job.total_bytes_processed
    log.info("GDELT dry run (project %s): %.2f GiB would be processed", client.project, n / 2**30)
    return n


def fetch_gdelt(sql_path=config.GDELT_SQL, cache=config.GDELT_CACHE) -> pd.DataFrame:
    """Run the GDELT extraction query and write the Parquet cache."""
    n_bytes = dry_run(sql_path)
    if n_bytes > MAX_BYTES_BILLED:
        raise RuntimeError(f"Dry run estimates {n_bytes / 2**30:.1f} GiB, above the "
                           f"{MAX_BYTES_BILLED / 2**30:.0f} GiB guard. Tighten the query.")
    client, bigquery = _bq_client()
    job = client.query(
        sql_path.read_text(),
        job_config=bigquery.QueryJobConfig(maximum_bytes_billed=MAX_BYTES_BILLED),
    )
    df = job.to_dataframe(create_bqstorage_client=True, progress_bar_type=None)
    log.info("GDELT query done: %d rows, %.2f GiB billed", len(df),
             (job.total_bytes_billed or 0) / 2**30)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False, compression="zstd")
    log.info("GDELT cache written: %s (%.1f MB)", cache.name, cache.stat().st_size / 1e6)
    return df


def load_gdelt(cache=config.GDELT_CACHE) -> pd.DataFrame:
    """Read-through cache: load the committed Parquet, or query BigQuery if absent."""
    if cache.exists():
        df = pd.read_parquet(cache)
        log.info("GDELT loaded from cache: %d rows x %d cols (%s)", *df.shape, cache.name)
        return df
    log.warning("GDELT cache %s missing: querying BigQuery (needs credentials)", cache.name)
    return fetch_gdelt(cache=cache)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true", help="print the byte estimate only")
    g.add_argument("--fetch", action="store_true", help="run the query and (over)write the cache")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
    else:
        fetch_gdelt()
