"""Executes dashboard/app.py against a minimal fake `streamlit` to catch runtime errors.
Not a UI test (layout/interactivity are untested); it exercises every code path's logic.
Usage: python tests/smoke_dashboard.py [upload]
"""
import os
import runpy
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODE = sys.argv[1] if len(sys.argv) > 1 else "noupload"
OUT = Path("/tmp/dash_figs"); OUT.mkdir(exist_ok=True)
log = {"error": [], "warning": [], "fig": 0, "dataframes": 0}


class Ctx:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, n): return getattr(st, n)


st = types.ModuleType("streamlit")
st.session_state = {}
st.set_page_config = lambda **k: None
def cache_data(f=None, **k): return f if callable(f) else (lambda g: g)
st.cache_data = cache_data
st.tabs = lambda labels: [Ctx() for _ in labels]
st.columns = lambda n: [Ctx() for _ in range(n if isinstance(n, int) else len(n))]
st.spinner = lambda *a, **k: Ctx()
st.slider = lambda label, mn, mx, value=None, step=None, **k: value
st.selectbox = lambda label, options, index=0, **k: list(options)[index]
st.number_input = lambda label, mn, mx, value, **k: value
st.text_input = lambda label, value="", **k: value
st.button = lambda *a, **k: True
def file_uploader(*a, **k):
    return open("/tmp/synth_pair.csv") if MODE == "upload" else None
st.file_uploader = file_uploader
def pyplot(fig, **k):
    log["fig"] += 1; fig.savefig(OUT / f"{MODE}_{log['fig']}.png", dpi=70); plt.close(fig)
st.pyplot = pyplot
st.dataframe = lambda df, **k: log.__setitem__("dataframes", log["dataframes"] + 1)
st.error = lambda m, **k: log["error"].append(str(m))
st.warning = lambda m, **k: log["warning"].append(str(m))
for n in ("title", "caption", "markdown", "header", "subheader", "info", "metric", "divider", "text"):
    setattr(st, n, lambda *a, **k: None)
sys.modules["streamlit"] = st

if MODE == "upload":
    from src.strategy.simulate import simulate_pair
    d = simulate_pair(n=1500, seed=3, break_at=1100, break_phi=1.0, break_jump=0.03)
    d.index.name = "date"; d.to_csv("/tmp/synth_pair.csv")

runpy.run_path(str(ROOT / "dashboard" / "app.py"), run_name="__main__")
print(MODE, "OK | figures:", log["fig"], "| tables:", log["dataframes"])
print("errors  :", [e[:140] for e in log["error"]])
print("warnings:", [w[:80] for w in log["warning"]])
