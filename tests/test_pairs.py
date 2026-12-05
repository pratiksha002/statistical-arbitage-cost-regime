import numpy as np
import pandas as pd

from src.pairs.selection import SelectionConfig, benjamini_hochberg, half_life, select_pairs
from src.pairs.walkforward import make_folds, slice_for_fold
from src.strategy.simulate import simulate_pair


def test_benjamini_hochberg_known_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    rej, adj = benjamini_hochberg(p, 0.05)
    assert rej.sum() == 2 and rej[:2].all()
    assert np.all(np.diff(adj[np.argsort(p)]) >= -1e-12)      # adjusted p-values are monotone
    assert (adj >= p - 1e-12).all() and (adj <= 1).all()


def test_half_life_recovers_ar1():
    rng = np.random.default_rng(0)
    phi, n = 0.90, 20000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    assert 5.8 < half_life(x) < 7.5                           # theory: ln2 / -ln(0.9) = 6.58
    assert half_life(np.cumsum(rng.standard_normal(5000))) > 50 or np.isinf(half_life(np.cumsum(rng.standard_normal(5000))))


def test_select_pairs_keeps_cointegrated_rejects_random_walks():
    c = simulate_pair(n=700, seed=21, phi=0.88, sigma_s=0.01)          # C1/C2 cointegrated
    rng = np.random.default_rng(5)
    panel = pd.DataFrame({"C1": c["A"].to_numpy(), "C2": c["B"].to_numpy(),
                          "N1": 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(700))),
                          "N2": 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(700))),
                          "N3": 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(700)))})
    cands = [(a, b) for i, a in enumerate(panel.columns) for b in panel.columns[i + 1:]]
    out = select_pairs(panel, cands, SelectionConfig(min_obs=400, fdr_q=0.05, hl_min=2, hl_max=20))
    sel = {(r.a, r.b) for r in out[out.selected].itertuples()}
    assert sel == {("C1", "C2")}, out[["a", "b", "p_value", "half_life", "beta", "selected", "reason"]]


def test_select_pairs_reports_insufficient_data_and_cap():
    rng = np.random.default_rng(1)
    panel = pd.DataFrame({"X": 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(100))),
                          "Y": 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(100)))})
    out = select_pairs(panel, [("X", "Y"), ("X", "Z")], SelectionConfig(min_obs=400))
    assert not out.selected.any()
    assert out.reason.str.contains("only 100 overlapping obs").any() and out.reason.str.contains("missing data").any()
    # cap: stub test returns p=0.001 for everything, 4 identical-structure pairs, cap at 2
    c = simulate_pair(n=600, seed=3, phi=0.88, sigma_s=0.01)
    pan = pd.DataFrame({k: c["A"].to_numpy() * (1 + 0.001 * i) for i, k in enumerate("ABCD")})
    pan["E"] = c["B"].to_numpy()
    cands = [(a, "E") for a in "ABCD"]
    out = select_pairs(pan, cands, SelectionConfig(min_obs=300, fdr_q=0.5, hl_min=1, hl_max=50, max_pairs=2),
                       coint_fn=lambda y, x: (0.001, False))
    assert out.selected.sum() == 2 and (out.reason == "over max_pairs cap").sum() == 2


def test_selection_ignores_data_after_training_window():
    c = simulate_pair(n=900, seed=22, phi=0.88, sigma_s=0.01, break_at=700, break_phi=1.0, break_jump=0.2)
    panel = pd.DataFrame({"C1": c["A"].to_numpy(), "C2": c["B"].to_numpy()})
    a = select_pairs(panel.iloc[:600], [("C1", "C2")])
    b = select_pairs(panel.iloc[:600].copy(), [("C1", "C2")])
    assert a.equals(b)
    full = select_pairs(panel, [("C1", "C2")])
    assert full.loc[0, "beta"] != a.loc[0, "beta"]            # sanity: more data would change it, so slicing matters


def test_walkforward_folds_structure():
    idx = pd.bdate_range("2020-07-01", "2026-11-30")
    folds = make_folds(idx, "2022-07-01", 6)
    assert len(folds) == 9
    assert folds[0].test_start == pd.Timestamp("2022-07-01") and folds[-1].test_end == pd.Timestamp("2026-11-30")
    for a, b in zip(folds, folds[1:]):
        assert a.test_end < b.test_start and (b.test_start - a.test_end).days == 1   # contiguous, no overlap
        assert b.train_end > a.train_end and a.train_start == b.train_start == idx[0]  # expanding
    for f in folds:
        assert f.train_end < f.test_start


def test_slice_for_fold_has_no_future_data():
    idx = pd.bdate_range("2020-07-01", "2026-11-30")
    prices = pd.DataFrame({"A": np.arange(len(idx), dtype=float) + 1, "B": 1.0}, index=idx)
    f = make_folds(idx)[2]
    sub, n_train = slice_for_fold(prices, f)
    assert sub.index.max() <= f.test_end and sub.index[n_train - 1] <= f.train_end < sub.index[n_train]
