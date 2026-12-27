"""Full rebalance at the next open. Forward labels never enter the ledger."""

import json
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd

from .config import reserve, write_json
from .data import Panel, split_file
from .metrics import ratio
from .prices import load_prices

PROTOCOL = "next-open-v2"


def validate_options(options):
    if (
        options["cost_mode"] != "closed"
        or not np.isfinite([v for k, v in options.items() if k != "cost_mode"]).all()
        or options["annual_days"] < 1
        or options["risk_free"] <= -1
        or not 0 <= options["cost_bps"] < 10000
    ):
        raise ValueError("Invalid liquidation cost, annualization or risk-free rate")


@dataclass
class Execution:
    """A compact grid of signals, stock eligibility and observed prices."""

    prices: object
    slots: np.ndarray
    eligible: np.ndarray
    fingerprint: str

    @classmethod
    def load(cls, directory, dataset):
        with Panel(split_file(directory, "test"), dataset=dataset, include_returns=False) as panel:
            prices = load_prices(directory, panel)
            slots = panel.ends + panel.grid.shape[-1] - 1
            if slots[0] + 1 >= len(prices.times):
                raise ValueError("No next open in the test period")
            return cls(prices, slots, panel.valid[panel.ends], prices.fingerprint)

    @property
    def first(self):
        return int(self.slots[0]) + 1

    @property
    def signals(self):
        # The final close is available to evaluate forecasts, but cannot generate a fill.
        return self.slots[self.slots + 1 < len(self.prices.times)]

    def read(self, run):
        with h5py.File(run.predictions) as h:
            attrs = dict(h.attrs)
            if any(attrs[k] != v for k, v in run.identity.items()):
                raise ValueError("Prediction identity differs from requested run")
            if not (
                np.array_equal(self.prices.times[self.slots], h["time"].asstr()[:])
                and np.array_equal(self.prices.symbols, h["ticker"].asstr()[:])
            ):
                raise ValueError("Prediction and execution keys differ")
            offsets = h["offset"][:]
            ids = h["symbol"][:]
            scores = h["prediction"][:]
            if not (
                offsets[0] == 0
                and offsets[-1] == len(scores)
                and np.isfinite(scores).all()
                and np.array_equal(np.diff(offsets), self.eligible.sum(1))
                and np.array_equal(ids, np.nonzero(self.eligible)[1])
            ):
                raise ValueError("Prediction coverage or values differ from the test panel")
        return attrs, offsets, ids, scores


def cross_section(inputs, order):
    """Split the current eligible scores at their median. Ties receive no target."""
    _, offsets, symbol, prediction = inputs
    part = slice(offsets[order], offsets[order + 1])
    pred = prediction[part].astype(float)
    middle = np.median(pred)
    return pred, symbol[part], np.flatnonzero(pred > middle), np.flatnonzero(pred < middle)


def targets(execution, inputs):
    """Equal allocations depend only on scores, so they can be computed in advance."""
    weights = np.zeros((len(execution.signals), len(execution.prices.symbols)), dtype="f4")
    for i in range(len(weights)):
        _, ids, high, low = cross_section(inputs, i)
        if len(high) and len(low):
            weights[i, ids[high]] = 0.5 / len(high)
            weights[i, ids[low]] = -0.5 / len(low)
    return weights


def ledger(execution, weights, options, *, decide=None):
    """Track the same targets before and after the fixed liquidation fee.

    When supplied, decide writes each row of the target matrix via its return
    value. It sees net holdings marked at the signal close, before the next
    bar's prices or fill mask. Both accounts then trade the same targets.
    Balances are signed marked stock notionals. The financing balance is implicit
    in equity minus their sum. Orders reference pre-fee NAV at the open.
    """
    prices = execution.prices
    first = execution.first
    signals = execution.signals
    if weights.shape != (len(signals), len(prices.symbols)) or not np.isfinite(weights).all():
        raise ValueError("Invalid target weights")
    nav = np.ones(2)
    held = np.zeros((2, len(prices.symbols)))
    last = np.full(len(prices.symbols), np.nan)
    output = []
    order = 0
    for i in range(first, len(prices.times)):
        rebalance = order < len(signals) and signals[order] == i - 1
        if rebalance and decide is not None:
            weights[order] = decide(order, i - 1, held[0] / nav[0])
            if not np.isfinite(weights[order]).all():
                raise ValueError("Invalid target weights")
        opening = prices.opening[i]
        quoted = np.isfinite(opening)
        # Hold over gaps. A stale price marks an existing position but cannot fill an order.
        move = np.divide(opening, last, out=np.ones_like(last), where=quoted & np.isfinite(last))
        prior = held * move
        equity = nav + (prior - held).sum(axis=1)
        if np.any(equity <= 0):
            raise ValueError("Insolvent portfolio before rebalancing")
        fill = prices.traded[i]
        after = prior.copy()
        if rebalance:
            desired = equity[:, None] * weights[order]
            # Zero-volume bars can reject fills ex post. No replacement or rescaling.
            np.copyto(after, desired, where=fill)
            order += 1
        trade = after[0] - prior[0]
        # Reductions in absolute exposure count once. Reversing a position
        # closes its old size, and the newly opened leg is free in closed mode.
        closed = np.minimum(np.abs(prior[0]), np.maximum(-np.sign(prior[0]) * trade, 0)).sum()
        bought = trade.clip(min=0).sum()
        sold = (-trade).clip(min=0).sum()
        last = np.where(quoted, prices.close[i], last)
        held = after * np.divide(last, opening, out=np.ones_like(last), where=quoted)
        end = equity + (held - after).sum(axis=1)
        if i == len(prices.times) - 1:
            # A short cover is a purchase. Keep unfilled positions at the last mark.
            unwind = -held[0, fill]
            closed += np.abs(unwind).sum()
            bought += unwind.clip(min=0).sum()
            sold += (-unwind).clip(min=0).sum()
            held[:, fill] = 0
        fee = closed * options["cost_bps"] / 10000
        end[0] -= fee
        if not np.isfinite(end).all() or np.any(end <= 0):
            raise ValueError(f"Invalid wealth at {prices.times[i]}")
        net, gross = end / nav - 1
        output.append(
            (
                prices.times[i],
                net,
                gross,
                bought / nav[0],
                sold / nav[0],
                closed / nav[0],
                fee / nav[0],
                end[0],
                np.abs(held[0]).sum() / end[0],
                held[0].sum() / end[0],
            )
        )
        nav = end
    df = pd.DataFrame(
        output,
        columns=[
            "time",
            "net",
            "gross",
            "buy",
            "sell",
            "closed",
            "cost",
            "nav",
            "exposure",
            "imbalance",
        ],
    ).set_index("time")
    df["turnover"] = (df.buy + df.sell) / 2
    return df


def daily_returns(pnl):
    return (1 + pnl[["net", "gross"]]).groupby(pnl.index.str[:8]).prod() - 1


def path_statistics(returns, annual_days, risk_free):
    """Calculate statistics on one daily return path, including its starting unit of capital."""
    annual = float(returns.mean() * annual_days)
    volatility = float(returns.std(ddof=1) * np.sqrt(annual_days)) if len(returns) > 1 else None
    wealth = np.r_[1.0, (1 + returns).cumprod()]
    return dict(
        cumulative_pnl=float(wealth[-1] - 1),
        annual_return=annual,
        annual_volatility=volatility,
        return_to_volatility=ratio(annual, volatility) if volatility else None,
        geometric_return=float(np.expm1(np.log(wealth[-1]) * annual_days / len(returns))),
        sharpe=ratio(annual - risk_free, volatility) if volatility else None,
        # There is no supplied reference return series for portfolio IR.
        ir=None,
        max_drawdown=float((1 - wealth / np.maximum.accumulate(wealth)).max()),
    )


def summarize(pnl, annual_days, risk_free):
    daily = daily_returns(pnl)
    return dict(
        intervals=len(pnl),
        days=len(daily),
        first_fill=pnl.index[0],
        last_mark=pnl.index[-1],
        gross_return=float((1 + daily.gross).prod() - 1),
        **path_statistics(daily.net, annual_days, risk_free),
        turnover=float(pnl.turnover.mean()),
        end_exposure=float(pnl.exposure.iloc[-1]),
        buy_volume=float(pnl.buy.sum()),
        sell_volume=float(pnl.sell.sum()),
        closed_volume=float(pnl.closed.sum()),
    )


def save_backtest(run, options, epoch, pnl, execution, *, reuse=False, optimization=None):
    dest = run.metrics / ("backtest.json" if optimization is None else "optimized.json")
    intervals = run.metrics / ("portfolio.csv.gz" if optimization is None else "optimized.csv.gz")
    report = {
        **run.identity,
        "epoch": int(epoch),
        "protocol": PROTOCOL,
        "price_grid": execution.fingerprint,
        **options,
        **summarize(pnl, options["annual_days"], options["risk_free"]),
    }
    if optimization is not None:
        report["optimization"] = optimization
    if reuse and dest.is_file() and intervals.is_file():
        if json.loads(dest.read_text()) != report:
            raise ValueError(
                "Existing backtest differs. Match its settings or select another --out."
            )
        pd.testing.assert_frame_equal(
            pd.read_csv(intervals, index_col="time"), pnl, rtol=1e-10, atol=1e-12
        )
        return
    reserve(dest, intervals)
    pnl.to_csv(intervals)
    write_json(dest, report)
    print(json.dumps(report, indent=2))


def backtest(run, cfg, data):
    options = cfg["backtest"]
    validate_options(options)
    reserve(run.metrics / "backtest.json", run.metrics / "portfolio.csv.gz")
    execution = Execution.load(run.inputs(data), cfg["dataset"])
    inputs = execution.read(run)
    pnl = ledger(execution, targets(execution, inputs), options)
    save_backtest(run, options, inputs[0]["epoch"], pnl, execution)
