"""Download adjusted closes for the point-in-time universe and write a data-quality report.

    python scripts/download_universe.py            # needs internet + yfinance (pip install -r requirements.txt)
Outputs (data/ is gitignored; the report goes to results/ so it can be committed):
    data/raw/panel.csv            adjusted closes, one column per symbol
    results/data_quality.csv      per-symbol status, flags, and whether the symbol can ever enter a pair
Prints NO returns or performance, only data-quality information.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loader import yf_download_close
from src.data.panel import build_panel
from src.pairs.walkforward import make_folds
from src.universe import load_universe
from src.universe.membership import relevant_symbols

START, END = "2020-07-01", "2026-12-01"      # yfinance `end` is exclusive: this includes 2026-11-30
U = load_universe()
panel, report = build_panel(U, START, END, yf_download_close)
folds = make_folds(pd.bdate_range(START, "2026-11-30"))
rel = relevant_symbols(U, folds)
report["relevant"] = report["symbol"].isin(rel)
Path("data/raw").mkdir(parents=True, exist_ok=True)
Path("results").mkdir(exist_ok=True)
panel.to_csv("data/raw/panel.csv")
report.to_csv("results/data_quality.csv", index=False)
print("All symbols :", report["status"].value_counts().to_dict())
print("Relevant    :", report[report.relevant]["status"].value_counts().to_dict(), f"({len(rel)} symbols can enter a pair)")
bad = report[(report.status != "ok") & report.relevant]
print("\nNeeds review (relevant symbols only):")
print(bad[["symbol", "yahoo", "status", "n", "issues"]].to_string(index=False) if len(bad) else "none")
