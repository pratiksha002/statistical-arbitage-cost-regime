"""Distribution-drift gates for the spread: KS (naive / window-null) and PSI.

Reference R = spread values in the training window. Current C_t = the last k spread values
ending at t (causal: uses only data <= t).

* ks_naive        : two-sample KS test p-value < alpha. Assumes independent samples, which
                    autocorrelated spreads violate, so it raises many false alarms.
* ks_window_null  : KS statistic compared with an empirical null built from contiguous
                    k-windows of the reference itself (preserves autocorrelation).
* psi             : Population Stability Index on quantile bins of the reference.
A hysteresis rule keeps the gate closed until `release` consecutive non-alert days.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

from src.gates.adf import adf_alert


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 5, eps: float = 1e-4) -> float:
    edges = np.quantile(ref, np.linspace(0.0, 1.0, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    pr = np.histogram(ref, edges)[0] / len(ref)
    pc = np.histogram(cur, edges)[0] / len(cur)
    pr, pc = np.clip(pr, eps, None), np.clip(pc, eps, None)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def ks_window_null(ref: np.ndarray, k: int, step: int = 2) -> np.ndarray:
    """KS statistics of contiguous k-windows of `ref` vs the rest of `ref` (empirical null)."""
    out = []
    for j in range(0, len(ref) - k + 1, step):
        rest = np.concatenate([ref[:j], ref[j + k:]])
        out.append(ks_2samp(ref[j:j + k], rest).statistic)
    return np.asarray(out)


def psi_window_null(ref: np.ndarray, k: int, bins: int = 5, step: int = 2) -> np.ndarray:
    """PSI of contiguous k-windows of `ref` vs the rest of `ref` (empirical null)."""
    out = []
    for j in range(0, len(ref) - k + 1, step):
        rest = np.concatenate([ref[:j], ref[j + k:]])
        out.append(psi(rest, ref[j:j + k], bins))
    return np.asarray(out)


def raw_alerts(spread: np.ndarray, n_ref: int, k: int = 60, method: str = "ks_or_psi",
               alpha: float = 0.01, psi_thr: float = 0.25, bins: int = 5,
               times: np.ndarray | None = None, adf_window: int = 120,
               adf_level: float = 0.10) -> np.ndarray:
    """Boolean alert per time index (False where not evaluated). Causal."""
    n = len(spread)
    ref = np.asarray(spread[:n_ref], dtype=float)
    alerts = np.zeros(n, dtype=bool)
    ts = np.arange(n_ref, n) if times is None else np.asarray(times)
    crit = psi_crit = None
    if method in ("ks_window_null", "ks_or_psi", "ks_or_psi_fixed"):
        crit = np.quantile(ks_window_null(ref, k), 1.0 - alpha)
    if method in ("psi_null", "ks_or_psi"):
        psi_crit = np.quantile(psi_window_null(ref, k, bins), 1.0 - alpha)
    for t in ts:
        if method == "coint_adf":
            w = np.asarray(spread[max(0, t - adf_window + 1): t + 1], dtype=float)
            alerts[t] = len(w) == adf_window and adf_alert(w, adf_level)
            continue
        w = np.asarray(spread[max(0, t - k + 1): t + 1], dtype=float)
        if len(w) < k:
            continue
        if method == "ks_naive":
            a = ks_2samp(w, ref).pvalue < alpha
        elif method == "ks_window_null":
            a = ks_2samp(w, ref).statistic > crit
        elif method == "psi":
            a = psi(ref, w, bins) > psi_thr
        elif method == "psi_null":
            a = psi(ref, w, bins) > psi_crit
        elif method == "ks_or_psi":          # proposed gate: both statistics calibrated on the autocorrelated null
            a = (ks_2samp(w, ref).statistic > crit) or (psi(ref, w, bins) > psi_crit)
        elif method == "ks_or_psi_fixed":    # as originally specified: fixed PSI > 0.25
            a = (ks_2samp(w, ref).statistic > crit) or (psi(ref, w, bins) > psi_thr)
        else:
            raise ValueError(f"unknown method {method}")
        alerts[t] = a
    return alerts


def apply_hysteresis(alerts: np.ndarray, release: int = 5) -> np.ndarray:
    active = np.zeros(len(alerts), dtype=bool)
    on, calm = False, 0
    for t, a in enumerate(alerts):
        if a:
            on, calm = True, 0
        elif on:
            calm += 1
            if calm >= release:
                on = False
        active[t] = on
    return active


def drift_gate(spread: np.ndarray, n_ref: int, k: int = 60, method: str = "ks_or_psi",
               alpha: float = 0.01, psi_thr: float = 0.25, bins: int = 5, release: int = 5,
               adf_window: int = 120, adf_level: float = 0.10):
    """Returns (gate_active, raw_alerts). gate_active[t] True => block new entries at t."""
    a = raw_alerts(spread, n_ref, k, method, alpha, psi_thr, bins, adf_window=adf_window,
                   adf_level=adf_level)
    return apply_hysteresis(a, release), a


def false_alarm_rates(phi: float, k: int = 60, n_ref: int = 500, n_test: int = 300,
                      n_sims: int = 40, alpha: float = 0.01, psi_thr: float = 0.25,
                      bins: int = 5, stride: int = 5, seed: int = 42) -> dict:
    """Share of evaluated windows that alert on a STATIONARY AR(1) series (truth: no drift)."""
    rng = np.random.default_rng(seed)
    res = {"ks_naive": [], "ks_window_null": [], "psi": [], "psi_null": [], "ks_or_psi": [], "coint_adf": []}
    times = np.arange(n_ref, n_ref + n_test, stride)
    for _ in range(n_sims):
        e = rng.standard_normal(n_ref + n_test)
        x = np.empty_like(e)
        x[0] = e[0] / np.sqrt(1 - phi ** 2)
        for t in range(1, len(e)):
            x[t] = phi * x[t - 1] + e[t]
        for m in res:
            a = raw_alerts(x, n_ref, k, m, alpha, psi_thr, bins, times=times)
            res[m].append(a[times].mean())
    return {m: float(np.mean(v)) for m, v in res.items()}
