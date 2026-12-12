"""One-off helper: export the Phase 1/2 parquet files to CSV for the Phase 4 app.

Run once from the phase4 folder:  python3 tools/export_csv.py
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
P1 = HERE.parent / "-CSE-587-DIC-Project" / "Phase 1" / "data" / "processed"
P2 = HERE.parent / "-CSE-587-DIC-Project" / "Phase 2" / "data"
out_data = HERE / "data"
out_check = HERE / "tools" / "_check"
out_check.mkdir(parents=True, exist_ok=True)

jobs = [
    (P1 / "daily_merged.parquet", out_data / "daily_merged.csv"),
    (P1 / "model_ready.parquet", out_check / "model_ready.csv"),
    (P2 / "trimmed_scaled.parquet", out_check / "trimmed_scaled.csv"),
]
for src, dst in jobs:
    df = pd.read_parquet(src)
    df.to_csv(dst, index=True, index_label=df.index.name or "date")
    print(f"{src.name}: {df.shape} -> {dst.relative_to(HERE)}")
print("Done.")
