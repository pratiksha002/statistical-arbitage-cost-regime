"""Adjustment audit for RELEVANT symbols: raw vs vendor-adjusted closes. Prints only dates, no returns.

    python scripts/audit_adjustments.py
Writes results/adjustment_audit.csv. Review every row where a raw jump has no matching adjustment (possible
unadjusted corporate action) or an adjustment has no raw jump (possible misdated adjustment, like the
Trent case), and add the verdict to data/universe/data_events.csv."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.audit import adjustment_audit
from src.data.loader import yf_download_raw_and_adjusted
from src.pairs.walkforward import make_folds
from src.universe import load_universe
from src.universe.membership import relevant_symbols

U = load_universe()
rel = sorted(relevant_symbols(U, make_folds(pd.bdate_range("2020-07-01", "2026-11-30"))))
rows = []
for s in rel:
    try:
        d = yf_download_raw_and_adjusted(U.yahoo(s), "2020-07-01", "2026-12-01")
        a = adjustment_audit(d["raw"], d["adj"]) if len(d) else None
    except Exception as ex:
        rows.append(dict(symbol=s, note=f"failed: {str(ex)[:80]}")); continue
    if a is None:
        rows.append(dict(symbol=s, note="no data")); continue
    rows.append(dict(symbol=s, adjustment_dates=";".join(map(str, a["adjustment_dates"])),
                     raw_jump_dates=";".join(map(str, a["raw_jump_dates"])),
                     raw_jump_without_adjustment=";".join(map(str, a["raw_jump_without_adjustment"])),
                     adjustment_without_raw_jump=";".join(map(str, a["adjustment_without_raw_jump"])), note=""))
out = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
out.to_csv("results/adjustment_audit.csv", index=False)
flag = out[(out.get("raw_jump_without_adjustment", "") != "") | (out.get("adjustment_without_raw_jump", "") != "") | (out["note"] != "")]
print(flag.to_string(index=False) if len(flag) else "no discrepancies")
