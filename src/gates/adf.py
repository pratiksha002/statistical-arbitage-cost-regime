"""Cointegration-test gate: ADF unit-root test on the spread with the TRAINING hedge ratio fixed.

Because beta and alpha are not re-estimated inside the window, the test is a plain Dickey-Fuller
test on a known linear combination (constant, 1 lag), not an Engle-Granger test. The gate alerts when the
unit root is NOT rejected at `level`, i.e. when there is no longer statistical evidence that the
spread mean-reverts. Uses statsmodels.adfuller when installed; otherwise compares the t-statistic
with asymptotic Dickey-Fuller critical values (constant case) for the same decision.
"""
from __future__ import annotations

import numpy as np

from src.pairs.selection import _adf_tstat

CRIT = {0.01: -3.43, 0.05: -2.86, 0.10: -2.57}


def adf_alert(window: np.ndarray, level: float = 0.10) -> bool:
    w = np.asarray(window, dtype=float)
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        if level not in CRIT:
            raise ValueError(f"fallback supports levels {sorted(CRIT)}")
        return _adf_tstat(w, 1) > CRIT[level]
    return adfuller(w, maxlag=1, regression="c", autolag=None)[1] > level
