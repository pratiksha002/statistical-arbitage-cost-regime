"""Run configuration, file hashing and the pre-registration lock."""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.pairs.selection import SelectionConfig
from src.strategy.backtest import StratParams


def _default_variants() -> dict:
    return {
        "ungated": None,
        "ks_psi": dict(method="ks_or_psi", k=60, alpha=0.01, bins=5, release=5),
        "coint_adf": dict(method="coint_adf", adf_window=120, adf_level=0.10, release=5),
    }


@dataclass(frozen=True)
class RunConfig:
    first_test_start: str = "2022-07-01"
    test_months: int = 6
    min_test_days: int = 40
    selection: SelectionConfig = SelectionConfig()
    strat: StratParams = StratParams()
    variants: dict = field(default_factory=_default_variants)
    slippage_grid: tuple = (0.0, 2.0, 5.0, 10.0, 20.0)
    bootstrap_block_days: int = 10
    bootstrap_resamples: int = 1000
    seed: int = 42
    require_statsmodels: bool = True


def load_run_config(path: str | Path = "config/params.yaml") -> RunConfig:
    c = yaml.safe_load(Path(path).read_text())
    sel, st, g, wf, run = c["selection"], c["strategy"], c["gate"], c["walk_forward"], c.get("run", {})
    hl = sel["half_life_days"]
    return RunConfig(
        first_test_start=str(wf["first_test_start"]), test_months=int(wf["test_months"]),
        min_test_days=int(run.get("min_test_days", 40)),
        selection=SelectionConfig(min_obs=int(sel["min_obs"]), fdr_q=float(sel["fdr_q"]), hl_min=float(hl[0]),
                                  hl_max=float(hl[1]), max_pairs=int(sel["max_pairs_per_fold"])),
        strat=StratParams(z_in=float(st["z_in"]), z_out=float(st["z_out"]), z_stop=float(st["z_stop"]),
                          z_window=int(st["z_window"]), max_hold=int(st["max_hold_days"]), delay=int(st["delay_days"]),
                          leg_notional=float(run.get("leg_notional", 1e7)), slippage_bps=0.0),
        variants={"ungated": None,
                  "ks_psi": dict(method="ks_or_psi", k=int(g["window_k"]), alpha=float(g["ks_alpha"]),
                                 bins=int(g["psi_bins"]), release=int(g["release_days"])),
                  "coint_adf": dict(method="coint_adf", adf_window=int(g["coint_gate_window"]),
                                    adf_level=float(g["coint_gate_p"]), release=int(g["release_days"]))},
        slippage_grid=tuple(float(x) for x in run.get("slippage_grid_bps", [0, 2, 5, 10, 20])),
        bootstrap_block_days=int(run.get("bootstrap_block_days", 10)),
        bootstrap_resamples=int(run.get("bootstrap_resamples", 1000)),
        seed=int(c.get("random_seed", 42)),
        require_statsmodels=bool(run.get("require_statsmodels", True)))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(cfg: RunConfig) -> str:
    blob = json.dumps({"cfg": cfg.__dict__, "sel": cfg.selection.__dict__, "strat": cfg.strat.__dict__},
                      default=str, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def assert_frozen(prereg_path: str | Path = "config/prereg.yaml", check_git_tag: bool = True) -> None:
    """Single-touch lock: real-data runs need prereg status 'frozen' (and the git tag prereg-v1)."""
    status = yaml.safe_load(Path(prereg_path).read_text()).get("status")
    if status != "frozen":
        raise PermissionError(f"{prereg_path} has status '{status}', not 'frozen'. Real-data test folds must be run only after "
                              "the pre-registration is frozen and tagged (git tag prereg-v1). To run anyway and log it as "
                              "UNFROZEN (this burns the held-out data), pass --allow-unfrozen.")
    if check_git_tag:
        out = subprocess.run(["git", "tag", "--list", "prereg-v1"], capture_output=True, text=True).stdout.strip()
        if out != "prereg-v1":
            raise PermissionError("Git tag 'prereg-v1' not found. Create it with: git tag prereg-v1")
