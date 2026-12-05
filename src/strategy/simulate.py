"""Synthetic cointegrated pair with an optional injected structural break.

log B_t   = log B_0 + cumulative (drift + vol * N(0,1))          (random walk)
log A_t   = alpha + beta * log B_t + s_t                          (cointegrated)
s_t       = phi * s_{t-1} + eta_t,   sd(s) = sigma_s  (stationary)  (AR(1) spread)

Break (from index `break_at`):
  break_phi        mean reversion changes to this value (1.0 = random walk, cointegration lost)
  break_jump       ONE-OFF shock added at the break day; with break_phi < 1 it decays (transient)
  break_shift      PERMANENT shift of the spread's long-run mean from the break day on
  break_sigma_mult volatility multiplier on the innovations
Everything is seeded, so results are reproducible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_pair(n: int = 1500, beta: float = 1.2, phi: float = 0.90, sigma_s: float = 0.008,
                  vol_x: float = 0.015, drift_x: float = 0.0002, break_at: int | None = None,
                  break_phi: float = 1.0, break_jump: float = 0.0, break_sigma_mult: float = 1.0,
                  break_shift: float = 0.0,
                  seed: int = 42, start: str = "2020-07-01") -> pd.DataFrame:
    if not (0.0 <= phi < 1.0):
        raise ValueError("phi must be in [0, 1) for a stationary pre-break spread")
    rng = np.random.default_rng(seed)
    eta_sd = sigma_s * np.sqrt(1.0 - phi ** 2)
    s = np.empty(n)                      # AR(1) component x_t (named s for brevity)
    s[0] = rng.normal(0.0, sigma_s)
    for t in range(1, n):
        if break_at is not None and t >= break_at:
            p, sd = break_phi, eta_sd * break_sigma_mult
            jump = break_jump if t == break_at else 0.0
        else:
            p, sd, jump = phi, eta_sd, 0.0
        s[t] = p * s[t - 1] + rng.normal(0.0, sd) + jump
    ln_b = np.log(1000.0) + np.cumsum(drift_x + vol_x * rng.standard_normal(n))
    shift = np.zeros(n)
    if break_at is not None:
        shift[break_at:] = break_shift
    ln_a = np.log(1500.0) - beta * np.log(1000.0) + beta * ln_b + s + shift
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"A": np.exp(ln_a), "B": np.exp(ln_b)}, index=idx)
