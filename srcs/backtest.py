"""Portfolio simulation from saved scores, independent of training and inference."""

import json

import h5py
import numpy as np
import pandas as pd

from .config import reserve, write_json
from .data import Panel, split_file
from .metrics import ratio


def returns(panel, scores, horizon, cost_bps):
    """Rebalance one cross section at a time. Missing names have zero weight."""
    if not np.array_equal(panel.labels, scores["time"].asstr()[:]) or not np.array_equal(
        panel.symbols, scores["ticker"].asstr()[:]
    ):
        raise ValueError("Timestamp or ticker universe differs from evaluation")
    offsets = scores["offset"][:]
    symbols = scores["symbol"]
    predictions = scores["prediction"]
    previous = np.zeros(len(panel.symbols))
    trade_after = 0
    records = []
    for i, end in enumerate(panel.ends):
        if end < trade_after:
            continue
        trade_after = end + horizon
        selection = slice(offsets[i], offsets[i + 1])
        ids = symbols[selection]
        if not np.array_equal(ids, np.flatnonzero(panel.valid[end])):
            raise ValueError(f"Stock coverage changed at {panel.labels[i]}")
        pred = predictions[selection]
        realized = panel.returns[panel.grid[end, ids, -1]]
        middle = np.median(pred)
        high, low = pred > middle, pred < middle
        positions = np.zeros_like(previous)
        if high.any() and low.any():
            positions[ids[high]] = 0.5 / high.sum()
            positions[ids[low]] = -0.5 / low.sum()
        gross = positions[ids] @ realized
        traded = np.abs(positions - previous).sum()
        records.append([panel.labels[i], gross, realized.mean(), traded])
        previous = positions
    records[-1][-1] += np.abs(previous).sum()
    df = pd.DataFrame(records, columns=["time", "gross", "benchmark", "traded"]).set_index("time")
    df["turnover"] = df.traded / 2
    df["net"] = df.gross - df.traded * cost_bps / 10000
    return df


def summarize(pnl, annual_days, risk_free):
    daily = (1 + pnl[["net", "benchmark"]]).groupby(pnl.index.str[:8]).prod() - 1
    active = daily.net - daily.benchmark
    excess = daily.net - ((1 + risk_free) ** (1 / annual_days) - 1)
    wealth = np.r_[1.0, (1 + daily.net).cumprod()]
    return dict(
        intervals=len(pnl),
        days=len(daily),
        annual_return=float(daily.net.mean() * annual_days),
        sharpe=ratio(excess.mean() * np.sqrt(annual_days), excess.std()),
        ir=ratio(active.mean() * np.sqrt(annual_days), active.std()),
        max_drawdown=float((1 - wealth / np.maximum.accumulate(wealth)).max()),
        turnover=float(pnl.turnover.mean()),
    )


def backtest(run, cfg, data):
    options = cfg["backtest"]
    horizon = options["horizon_bars"]
    cost = options["cost_bps"]
    annual = options["annual_days"]
    rf = options["risk_free"]
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Confirm a fixed forward return horizon with --horizon-bars N")
    if not np.isfinite([cost, annual, rf]).all() or cost < 0 or annual < 1 or rf <= -1:
        raise ValueError("Invalid transaction cost, annualization or risk-free rate")
    dest = run.metrics / "backtest.json"
    intervals = run.metrics / "portfolio.csv.gz"
    reserve(dest, intervals)
    with h5py.File(run.predictions) as scores:
        if any(scores.attrs[k] != v for k, v in run.identity.items()):
            raise ValueError("Prediction identity differs from requested run")
        dataset = json.loads(scores.attrs["dataset"])
        if len(dataset["slots"]) % horizon:
            raise ValueError("Use a fixed horizon dividing the number of bars per day")
        test = split_file(run.inputs(data), "test")
        with Panel(test, dataset=dataset) as panel:
            pnl = returns(panel, scores, horizon, cost)
    report = {**run.identity, **options, **summarize(pnl, annual, rf)}
    pnl.to_csv(intervals)
    write_json(dest, report)
    print(json.dumps(report, indent=2))
