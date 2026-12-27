"""Verify historical replay on original archived observations when available."""

import runpy
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from transalpha.config import data_root


def test_name_free_spread_replay():
    archive = (
        data_root() / "legacy/predict/csi300/transalpha_csi300_20240102_20241231_predictions.h5"
    )
    if not archive.is_file():
        pytest.skip("Requires the original private CSI 300 predictions")
    legacy = Path(__file__).resolve().parents[1] / "legacy"
    replay = runpy.run_path(str(legacy / "historical_metrics.py"))["measure"]
    measure = runpy.run_path(str(legacy / "spreads.py"))["measure"]
    raw = replay(archive, "csi300", "transalpha")
    assert raw == replay(archive, "csi500", "dlinear", name_adjustments=False)
    original = replay(archive, "csi300", "transalpha", name_adjustments=True)
    for key in ("ic", "rank_ic", "icir", "rank_icir", "ar", "mdd", "turnover"):
        assert original[key] == raw[key]
    assert raw["ir"] == pytest.approx(raw["ar"] / raw["ar_sd"])
    assert raw["sharpe"] == pytest.approx((raw["ar"] - 0.02) / raw["ar_sd"])
    with h5py.File(archive) as h:
        slots, times = pd.factorize(h["dates_15min"][:])
        ids, symbols = pd.factorize(h["tickers"][:])
        scores = np.full((len(times), len(symbols)), np.nan, dtype="f4")
        labels = np.full_like(scores, np.nan, dtype=float)
        scores[slots, ids] = h["y_pred_normalized"][:].ravel()
        labels[slots, ids] = h["original_returns"][:].ravel()
    result, daily = measure(scores, labels, times.astype(str))
    assert len(daily) == 241
    for new, old in zip(
        (
            "annual_return",
            "annual_volatility",
            "return_to_volatility",
            "sharpe",
            "max_drawdown",
            "turnover",
        ),
        ("ar", "ar_sd", "ir", "sharpe", "mdd", "turnover"),
        strict=True,
    ):
        assert result[new] == pytest.approx(raw[old], abs=1.0e-12)
