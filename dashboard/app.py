"""Prototype dashboard: Does stat-arb survive India's tax hikes?

Run:  streamlit run dashboard/app.py        (from the repository root)
Everything on tabs 1-3 is real code on real, sourced cost rates and SYNTHETIC prices.
Tab 4 is an EXPLORATORY real-data preview and is labelled as such.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.breakeven import edge_vs_cost            # noqa: E402
from src.costs import load_schedule, order_cost              # noqa: E402
from src.data.loader import fetch_pair, load_uploaded_csv    # noqa: E402
from src.strategy.backtest import REGIME_DATES, StratParams, replay_regimes, run_variant  # noqa: E402
from src.strategy.simulate import simulate_pair              # noqa: E402

CR = 1e7
GATE_CFG = dict(method="ks_or_psi", k=60)
st.set_page_config(page_title="Stat-arb vs India's tax hikes (prototype)", layout="wide")
SCHEDULE = load_schedule(ROOT / "config" / "cost_schedule.yaml")


@st.cache_data
def load_study():
    f = ROOT / "results" / "synthetic_study.json"
    return json.loads(f.read_text()) if f.exists() else None


@st.cache_data(show_spinner=False)
def run_pair(prices: pd.DataFrame, n_train: int, params: StratParams, gated: bool):
    res = run_variant(prices, n_train, params, SCHEDULE, GATE_CFG if gated else None)
    return res


def lakh(x):
    return x / 1e5


def metrics_table(base: dict, gated: dict) -> pd.DataFrame:
    def col(r):
        return {
            "Trades": r["n_trades"],
            "Gross P&L (Rs lakh)": round(lakh(r["gross_pnl"]), 2),
            "Costs (Rs lakh)": round(lakh(r["total_costs"]), 2),
            "Net P&L (Rs lakh)": round(lakh(r["net_pnl"]), 2),
            "Sharpe (ann.)": round(r["sharpe"], 2) if not np.isnan(r["sharpe"]) else "n/a",
            "Max drawdown (% capital)": round(r["max_drawdown_pct_capital"], 2),
            "CVaR95 daily (% capital)": round(r["cvar95_daily_pct"], 3),
            "Win rate": f"{r['win_rate']*100:.0f}%" if not np.isnan(r["win_rate"]) else "n/a",
            "Avg gross / trade (bps)": round(r["avg_gross_bps"], 1) if not np.isnan(r["avg_gross_bps"]) else "n/a",
            "Avg cost / trade (bps)": round(r["avg_cost_bps"], 1) if not np.isnan(r["avg_cost_bps"]) else "n/a",
        }
    return pd.DataFrame({"Ungated": col(base), "KS/PSI-gated": col(gated)})


def plot_run(prices, base, gated, n_train, break_at=None):
    idx = prices.index
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1.3]})
    ax[0].plot(idx, base["spread"], lw=0.8, color="#444")
    ax[0].axvline(idx[n_train], color="tab:blue", ls="--", lw=1)
    ax[0].text(idx[n_train], ax[0].get_ylim()[1], " train | test", va="top", fontsize=8, color="tab:blue")
    if break_at is not None:
        ax[0].axvline(idx[break_at], color="tab:red", ls="--", lw=1)
        ax[0].text(idx[break_at], ax[0].get_ylim()[0], " injected break", va="bottom", fontsize=8, color="tab:red")
    g = gated["gate"]
    ax[0].fill_between(idx, *ax[0].get_ylim(), where=g, color="tab:orange", alpha=0.25, label="gate closed (no new entries)")
    ax[0].set_ylabel("spread (log)")
    ax[0].legend(loc="upper left", fontsize=8)
    tidx = idx[n_train:]
    for r, name, c in ((base, "Ungated", "tab:red"), (gated, "KS/PSI-gated", "tab:green")):
        ax[1].plot(tidx, lakh(r["equity"]), label=name, color=c, lw=1.4)
        ax[2].plot(tidx, lakh(r["drawdown"]), color=c, lw=1.0)
    ax[1].set_ylabel("cumulative net P&L (Rs lakh)")
    ax[1].legend(fontsize=8)
    ax[2].set_ylabel("drawdown (Rs lakh)")
    fig.tight_layout()
    return fig


def regime_replay_table(res_dict: dict) -> pd.DataFrame:
    rows = []
    for k, v in res_dict.items():
        rows.append({"Regime": k, "Gross (lakh)": round(lakh(v["gross_pnl"]), 2),
                     "Costs (lakh)": round(lakh(v["total_costs"]), 2),
                     "Net (lakh)": round(lakh(v["net_pnl"]), 2)})
    return pd.DataFrame(rows)


tab0, tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "1 Cost regimes", "2 Break-even lab", "3 Synthetic lab", "4 Exploratory real pair"])

# ------------------------------------------------------------------ Overview
with tab0:
    st.title("Does stat-arb survive India's tax hikes?")
    st.caption("Prototype. Tabs 1-3 use real, sourced cost rates and synthetic prices. Tab 4 is a labelled exploratory preview.")
    st.markdown(
        "**Research question.** When India raises its transaction taxes, how much of a pairs-trading "
        "strategy's profit disappears, and does a simple KS/PSI drift gate protect it better than "
        "other stopping rules?")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Hypotheses (fixed before real-data testing)**")
        st.markdown(
            "- **H1** Net profit falls as STT rises across four regimes.\n"
            "- **H2** Frequent, small-gain pairs lose the most.\n"
            "- **H3** A KS/PSI gate cuts drawdown and tail loss.\n"
            "- **H4** The simple gate matches a cointegration-test gate.")
    with c2:
        st.markdown("**What is built**")
        st.markdown(
            "- Dated cost engine, 4 STT regimes (13 tests)\n"
            "- Causal backtester with cost replay (no look-ahead tests)\n"
            "- Drift gates: naive KS, autocorrelation-aware KS, PSI\n"
            "- Break-even calculator\n\n"
            "**Not built yet:** full real-data universe, pair selection on training data, "
            "cointegration-gate benchmark (H4), multiple-testing correction.")
    st.info("Honest status: no real-market conclusions yet. Results on synthetic data demonstrate "
            "the method, not performance in the market.")

# ------------------------------------------------------------------ Tab 1
with tab1:
    st.header("Cost of one pairs-trade round trip, by tax regime")
    cA, cB = st.columns(2)
    value_cr = cA.slider("Leg A notional (Rs crore)", 0.1, 10.0, 1.0, 0.1)
    beta_t1 = cB.slider("Hedge ratio beta (leg B = beta x leg A)", 0.5, 2.0, 1.0, 0.05)
    rows = []
    for name, d in REGIME_DATES.items():
        comp = dict(STT=0.0, Stamp=0.0, Exchange=0.0, SEBI=0.0, Brokerage=0.0, GST=0.0)
        for v in (value_cr * CR, beta_t1 * value_cr * CR):
            for side in ("buy", "sell"):
                c = order_cost(v, side, d, SCHEDULE)
                comp["STT"] += c.stt; comp["Stamp"] += c.stamp; comp["Exchange"] += c.exchange
                comp["SEBI"] += c.sebi; comp["Brokerage"] += c.brokerage; comp["GST"] += c.gst
        row = {k: x / (value_cr * CR) * 1e4 for k, x in comp.items()}
        row["regime"] = name
        row["STT rate on futures sale"] = f"{SCHEDULE.regime_for(d).stt_sell_pct:.4f}%"
        rows.append(row)
    df1 = pd.DataFrame(rows).set_index("regime")
    comps = ["STT", "Stamp", "Exchange", "SEBI", "Brokerage", "GST"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    df1[comps].plot(kind="bar", stacked=True, ax=ax, rot=0)
    ax.set_ylabel("round-trip cost, bps of leg-A notional (both legs)")
    ax.set_xlabel("")
    fig.tight_layout()
    st.pyplot(fig)
    show = df1[["STT rate on futures sale"] + comps].copy()
    show[comps] = show[comps].round(2)
    show["Total (bps)"] = df1[comps].sum(axis=1).round(2)
    st.dataframe(show)
    st.caption("Excludes slippage. Rates and verification status: docs/SOURCES.md. "
               "Brokerage is a generic discount-broker assumption: min(Rs 20, 0.03%) per order.")

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.header("Break-even lab: does a pair's edge survive each regime?")
    a, b, c, d_ = st.columns(4)
    sigma_bps = a.slider("Spread std-dev (bps)", 5, 300, 80)
    z_in = b.slider("Entry |z|", 1.0, 3.0, 2.0, 0.1)
    z_out = c.slider("Exit |z|", 0.0, 1.0, 0.25, 0.05)
    slip = d_.slider("Slippage per side (bps)", 0.0, 20.0, 2.0, 0.5)
    beta_t2 = st.slider("Hedge ratio beta", 0.5, 2.0, 1.0, 0.05, key="beta2")
    be = edge_vs_cost(sigma_bps / 1e4, z_in, z_out, beta_t2, slip, SCHEDULE)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    xs = np.arange(len(be))
    ax.bar(xs - 0.2, be["gross_edge_bps"], 0.4, label="gross edge if spread fully reverts", color="tab:green")
    ax.bar(xs + 0.2, be["cost_bps"], 0.4, label="round-trip cost (incl. slippage)", color="tab:red")
    ax.set_xticks(xs); ax.set_xticklabels(be["regime"]); ax.set_ylabel("bps of leg-A notional")
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    out = be[["regime", "gross_edge_bps", "cost_bps", "net_edge_bps", "cost_share_pct", "breakeven_sigma_s_bps"]].round(1)
    out.columns = ["Regime", "Gross edge (bps)", "Cost (bps)", "Net edge (bps)", "Cost / edge (%)", "Break-even spread std (bps)"]
    st.dataframe(out)
    st.caption("Simplified upper bound: edge = (z_in - z_out) x spread std. Real spreads revert only partly, "
               "stop out or time out. Read it as: taxes matter when the spread is narrow relative to costs.")

# ------------------------------------------------------------------ Tab 3
with tab3:
    st.header("Synthetic lab: a cointegrated pair that breaks")
    p1, p2, p3, p4 = st.columns(4)
    phi = p1.slider("Mean-reversion phi (higher = slower)", 0.5, 0.97, 0.90, 0.01)
    sig = p2.slider("Spread std-dev (%)", 0.1, 3.0, 0.8, 0.1)
    brk = p3.selectbox("Structural break", ["Loses cointegration at day 900", "No break"], index=0)
    seed = p4.number_input("Random seed", 0, 9999, 7)
    q1, q2, q3 = st.columns(3)
    slip3 = q1.slider("Slippage per side (bps)", 0.0, 20.0, 0.0, 0.5, key="slip3")
    delay3 = q2.selectbox("Execution delay (days)", [0, 1, 2], index=1)
    jump = q3.slider("Level jump at break (%)", 0.0, 6.0, 3.0, 0.5)
    break_at = 900 if brk.startswith("Loses") else None
    df = simulate_pair(n=1500, phi=phi, sigma_s=sig / 100, seed=int(seed), break_at=break_at,
                       break_phi=1.0, break_jump=jump / 100)
    params = StratParams(slippage_bps=slip3, delay=int(delay3))
    with st.spinner("Running backtests..."):
        base = run_pair(df, 500, params, False)
        gated = run_pair(df, 500, params, True)
    st.pyplot(plot_run(df, base, gated, 500, break_at))
    st.dataframe(metrics_table(base, gated))
    st.markdown("**Same trades, re-priced under each tax regime** (trades do not change; only costs do)")
    r1, r2 = st.columns(2)
    with r1:
        st.caption("Ungated")
        st.dataframe(regime_replay_table(replay_regimes(base, df.index, SCHEDULE, slip3)))
    with r2:
        st.caption("KS/PSI-gated")
        st.dataframe(regime_replay_table(replay_regimes(gated, df.index, SCHEDULE, slip3)))

    study = load_study()
    st.divider()
    st.subheader("Why the gate is calibrated: false alarms on a spread with NO change")
    if study:
        fa = pd.DataFrame(study["false_alarms"]).T
        fa.index = [f"phi={i}" for i in fa.index]
        fa = fa.rename(columns={"ks_naive": "KS naive (p<0.01)", "psi": "PSI fixed (>0.25)",
                                "ks_window_null": "KS autocorr-aware", "psi_null": "PSI calibrated",
                                "ks_or_psi": "Proposed gate (KS or PSI)"})
        fig, ax = plt.subplots(figsize=(8, 3.4))
        (fa * 100).plot(kind="bar", ax=ax, rot=0)
        ax.set_ylabel("% of windows that raise an alert"); ax.axhline(1, color="k", ls=":", lw=0.8)
        ax.legend(fontsize=7)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("Dotted line = 1% nominal level. The naive KS test assumes independent observations; "
                   "spreads are autocorrelated, so it fires constantly. Calibrating on windows of the "
                   "reference itself keeps false alarms near 5-8% at any phi (not exactly 1%: the "
                   "reference is a finite sample).")
        st.subheader("20-seed study: gate vs no gate")
        rows = []
        for key, label in (("no_break", "No break"), ("with_break", "Break at day 900")):
            s = study[key]["summary"]
            rows.append({"Scenario": label,
                         "Net P&L ungated / gated (lakh)": f"{lakh(s['net_base']):.1f} / {lakh(s['net_gated']):.1f}",
                         "Max DD % ungated / gated": f"{s['mdd_base']:.2f} / {s['mdd_gated']:.2f}",
                         "CVaR95 daily % ungated / gated": f"{s['cvar_base']:.2f} / {s['cvar_gated']:.2f}",
                         "Seeds where gate has smaller drawdown": f"{s['share_seeds_gated_mdd_better']*100:.0f}%",
                         "Seeds where gate has higher net P&L": f"{s['share_seeds_gated_net_better']*100:.0f}%"})
        st.dataframe(pd.DataFrame(rows))
        st.caption("Reading: the gate buys protection against a break (smaller drawdown) at the price of "
                   "lost profit, and in a stable regime it only costs profit through false alarms. "
                   "Synthetic data: this validates the mechanism, not real-market performance.")
    else:
        st.warning("results/synthetic_study.json not found. Run: python experiments/synthetic_study.py")

# ------------------------------------------------------------------ Tab 4
with tab4:
    st.header("Exploratory real-data preview")
    st.warning("EXPLORATORY ONLY. Not pre-registered, one pair, one split, cash prices standing in for "
               "futures prices. Do not read this as evidence for or against any hypothesis. "
               "If several pairs are tried, all of them must be reported (multiple testing).")
    pairs = {"HDFC Bank vs ICICI Bank": ("HDFCBANK.NS", "ICICIBANK.NS"),
             "TCS vs Infosys": ("TCS.NS", "INFY.NS"),
             "Kotak Bank vs Axis Bank": ("KOTAKBANK.NS", "AXISBANK.NS"),
             "Wipro vs HCL Tech": ("WIPRO.NS", "HCLTECH.NS")}
    e1, e2, e3, e4 = st.columns(4)
    pair_name = e1.selectbox("Pair (chosen by sector, not by performance)", list(pairs))
    start = e2.text_input("Start date", "2020-07-01")
    end = e3.text_input("End date", "2026-11-30")
    train_end = e4.text_input("Training ends", "2023-12-31")
    up = st.file_uploader("Or upload a CSV with columns date, A, B (daily closes)", type=["csv"])
    if st.button("Load data and run") or up is not None:
        try:
            prices = load_uploaded_csv(up) if up is not None else fetch_pair(*pairs[pair_name], start, end)
            prices = prices[prices.index >= pd.Timestamp("2020-07-01")]
            n_train = int((prices.index <= pd.Timestamp(train_end)).sum())
            if n_train < 250 or len(prices) - n_train < 150:
                st.error(f"Need >= 250 training and >= 150 test days; got {n_train} / {len(prices) - n_train}.")
            else:
                p_eg = None
                try:
                    from statsmodels.tsa.stattools import coint
                    p_eg = float(coint(np.log(prices["A"].to_numpy()[:n_train]),
                                       np.log(prices["B"].to_numpy()[:n_train]))[1])
                except Exception:
                    pass
                params = StratParams()
                base = run_pair(prices, n_train, params, False)
                gated = run_pair(prices, n_train, params, True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Training days / test days", f"{n_train} / {len(prices) - n_train}")
                m2.metric("Hedge ratio beta (training only)", f"{base['beta']:.3f}")
                m3.metric("Engle-Granger p (training only)", "n/a (install statsmodels)" if p_eg is None else f"{p_eg:.3f}")
                st.pyplot(plot_run(prices, base, gated, n_train))
                st.dataframe(metrics_table(base, gated))
                st.markdown("**Same trades re-priced under each regime**")
                st.dataframe(regime_replay_table(replay_regimes(base, prices.index, SCHEDULE)))
                if base["n_trades"] < 20:
                    st.warning(f"Only {base['n_trades']} trades: too few for any statistical statement.")
                st.caption("Costs in the metrics table use each trade's own execution date. "
                           "Test period may straddle regimes R3 and R4.")
        except Exception as ex:  # network, missing yfinance, bad tickers
            st.error(f"Could not load data: {ex}. Install yfinance and check your connection, "
                     "or upload a CSV instead.")
