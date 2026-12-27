"""Independent checks on saved scores, allocations, fills and performance."""

import json
import warnings

import h5py
import numpy as np
import pandas as pd

from .data import Panel, split_file
from .prices import load_prices
from .report import read_record


def _close(actual, expected, field, tol=1e-9):
    if (
        actual is None
        or expected is None
        or not np.allclose(actual, expected, atol=tol, rtol=0, equal_nan=True)
    ):
        raise ValueError(f"Verification failed for {field}")


def _standardize(x):
    centered = x - np.nanmean(x, axis=1, keepdims=True)
    scale = np.sqrt(np.nansum(centered**2, axis=1, keepdims=True))
    return np.divide(centered, scale, out=np.full_like(centered, np.nan), where=scale > 0)


def _trailing_variance(close, params):
    # An independent implementation using explicit trailing windows in small blocks.
    n = params["lookback"]
    ret = close[1:] / close[:-1] - 1.0
    history = np.pad(ret, ((n, 0), (0, 0)), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(history, n, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        var = np.vstack(
            [np.nanvar(windows[i : i + 64], axis=2, ddof=1) for i in range(0, len(close), 64)]
        )
        var /= np.nanmedian(np.where(var > 0, var, np.nan), axis=1)[:, None]
    return np.maximum(np.where(np.isfinite(var), var, 1), params["variance_floor"])


def reference(directory, dataset, params):
    with Panel(split_file(directory, "test"), dataset=dataset) as panel:
        prices = load_prices(directory, panel)
        mask = panel.valid[panel.ends]
        labels = panel.labels
        indices = panel.grid[panel.ends, :, -1]
        raw = np.where(mask, panel.returns[indices], np.nan)
        y = np.where(mask, panel.y[indices].astype(float), np.nan)
        _close(_standardize(raw), _standardize(y), "raw and normalized target alignment", 2e-7)
        return (prices, labels, mask, y, raw, _trailing_variance(prices.close, params))


def _forecasts(run, pred, y, raw, times, record):
    """Use average ranks independently of scipy.stats and check each interval."""
    frame = pd.read_csv(run.metrics / "intervals.csv.gz")
    if not np.array_equal(frame.time, times) or not np.array_equal(
        frame.stocks, np.isfinite(y).sum(1)
    ):
        raise ValueError("Interval keys differ")
    if (record["intervals"], record["rows"], record["days"]) != (
        len(times),
        int(frame.stocks.sum()),
        len(set(t[:8] for t in times)),
    ):
        raise ValueError("Forecast counts differ")
    gap = 0.0
    for name in ["ic", "rank_ic"]:

        def transform(x):
            if name == "rank_ic":
                x = pd.DataFrame(x).rank(axis=1, method="average").to_numpy()
            return _standardize(x)

        x = transform(pred)

        def cors(target):
            product = x * transform(target)
            return np.where(np.isfinite(product).any(axis=1), np.nansum(product, axis=1), np.nan)

        values = cors(raw)
        direct = cors(y)
        _close(values, frame[name], name, 1e-10)
        if np.isfinite(values).sum() != record[name + "_count"]:
            raise ValueError(f"Invalid {name} count")
        finite = values[np.isfinite(values)]
        mean = finite.mean() if len(finite) else None
        sd = finite.std(ddof=1) if len(finite) > 1 else None
        for key, value in [
            (name, mean),
            (name + "_std", sd),
            (name + "ir", mean / sd if sd else None),
        ]:
            if value is None or record[key] is None:
                if value is not record[key]:
                    raise ValueError(f"Invalid or missing {key}")
            else:
                _close(value, record[key], key)
        diff = abs(mean - np.nanmean(direct)) if mean is not None else 0.0
        if diff > 1e-6:
            raise ValueError(f"Raw return and target {name} differ")
        gap = max(diff, gap)
    return gap


def _allocation_gap(pred, equal, opt, risk, params, holdings):
    """Bound suboptimality by solving the dual of each capped, diagonal QP."""
    cap = params["max_weight"]
    eta = params["turnover_penalty"]
    half_l1 = 0.5 * params["l1_penalty"]
    previous = np.vstack([np.zeros(opt.shape[1]), opt[:-1]])
    worst = 0.0
    for i in range(0, len(pred), 256):
        block = slice(i, i + 256)
        p = pred[block]
        center = np.nanmedian(p, axis=1, keepdims=True)
        sign = np.where(p > center, 1, np.where(p < center, -1, 0))
        valid = (sign > 0).any(1) & (sign < 0).any(1)
        sign[~valid] = 0
        w = opt[block]
        if np.any(w * sign < 0) or np.any((sign == 0) & (w != 0)) or np.max(abs(w)) > cap + 1e-7:
            raise ValueError("Invalid sign, membership or cap")
        if not valid.any():
            _close(equal[block], 0, "flat forecast")
            continue
        std = np.nanstd(p, axis=1, keepdims=True)
        z = (p - np.nanmean(p, axis=1, keepdims=True)) / np.where(std > 0, std, 1)
        d = params["risk_aversion"] * risk[block] + eta
        for side in (1, -1):
            active = sign == side
            counts = active.sum(axis=1, keepdims=True)
            expected = 0.5 * active / np.maximum(1, counts)
            _close(np.maximum(side * equal[block], 0), expected, "equal allocation", 1e-7)
            size = np.maximum(side * w, 0)
            _close(size.sum(1), 0.5 * valid, "side exposure", 1.0e-6)
            b = np.where(active, side * (z + eta * previous[block]), 0.0)
            # In signed side coordinates, maximize a concave quadratic less
            # half_l1 * abs(size-h). Its maximizer is h clipped to an interval
            # around the quadratic optimum, then projected onto [0, cap].
            h = side * holdings[block]
            radius = half_l1 / d
            lo = (b - d * cap).min(1, keepdims=True) - half_l1
            hi = b.max(1, keepdims=True) + half_l1
            for _ in range(26):
                mid = (lo + hi) / 2
                center = (b - mid) / d
                x = np.clip(np.clip(h, center - radius, center + radius), 0, cap) * active
                over = x.sum(1, keepdims=True) > 0.5
                lo, hi = np.where(over, mid, lo), np.where(over, hi, mid)
            # Compare each saved side with the best feasible value via a dual upper bound.
            gap = ((x - size) * (b - mid - 0.5 * d * (x + size))).sum(1) + mid[:, 0] * (
                0.5 - size.sum(1)
            )
            gap += half_l1 * (np.abs(size - h) - np.abs(x - h)).sum(1)
            worst = max(worst, float(np.max(abs(gap[valid]))))
    if worst > 2e-6:
        raise ValueError(f"Optimizer objective gap {worst:g}")
    return worst


def _replay(prices, slots, equal, opt, options):
    """Reconstruct both ledgers using shares and cash, independent of marked notionals."""
    # First two accounts pay fees, then two zero-cost copies.
    cash = np.ones(4)
    shares = np.zeros((4, len(prices.symbols)))
    mark = np.zeros(shares.shape[1])
    out = []
    holdings = np.empty_like(opt, dtype=float)
    orders = {t + 1: j for j, t in enumerate(slots)}
    for i in range(slots[0] + 1, len(prices.times)):
        op = np.where(np.isfinite(prices.opening[i]), prices.opening[i], mark)
        fill = prices.traded[i]
        change = np.zeros_like(shares)
        if i in orders:
            j = orders[i]
            # Rebuild the net optimized account at the signal close. The
            # next opening mark must never enter the decision penalty.
            actual = shares[1] * mark
            holdings[j] = actual / (cash[1] + actual.sum())
            book = cash + shares @ op
            goal = np.stack([equal[j], opt[j], equal[j], opt[j]])
            change[:, fill] = (goal[:, fill] * book[:, None] / op[fill]) - shares[:, fill]
        before = np.abs(shares[:2])
        shares += change
        # Total traded shares = opened + closed, change in gross = opened - closed.
        reduced = 0.5 * (np.abs(change[:2]) + before - np.abs(shares[:2]))
        closed = reduced @ op
        cash -= change @ op
        traded = change[:2] * op
        bought = np.maximum(traded, 0).sum(1)
        sold = np.maximum(-traded, 0).sum(1)
        mark = np.where(np.isfinite(prices.close[i]), prices.close[i], mark)
        if i == len(prices.times) - 1:
            unwind = shares[:, fill] * mark[fill]
            closed += np.abs(unwind[:2]).sum(1)
            cash += unwind.sum(1)
            shares[:, fill] = 0.0
            bought += np.maximum(-unwind[:2], 0).sum(1)
            sold += np.maximum(unwind[:2], 0).sum(1)
        fees = closed * options["cost_bps"] * 1e-4
        cash[:2] -= fees
        values = cash + shares @ mark
        out.append(
            np.column_stack(
                [
                    values,
                    bought.tolist() + [0] * 2,
                    sold.tolist() + [0] * 2,
                    fees.tolist() + [0] * 2,
                    np.abs(shares) @ mark / values,
                    shares @ mark / values,
                    closed.tolist() + [0] * 2,
                ]
            )
        )
    return np.asarray(out), holdings


def _check_ledger(run, stem, record, path, j, clock):
    ledger = pd.read_csv(run.metrics / (stem + ".csv.gz"))
    if not np.array_equal(ledger.time, clock):
        raise ValueError("Execution timestamps differ")
    nav = path[:, :, 0]
    start = np.vstack([np.ones(4), nav[:-1]])
    returns = nav / start - 1
    flow = path[:, j, 1:4] / start[:, j, None]
    closed = path[:, j, 6] / start[:, j]
    _close(ledger.closed, closed, "closed notional")
    turnover = flow[:, :2].sum(1) * 0.5
    _close(ledger[["buy", "sell", "cost"]], flow, "trades and costs")
    _close(ledger[["net", "gross"]], returns[:, [j, j + 2]], "period returns")
    _close(ledger[["exposure", "imbalance"]], path[:, j, 4:6], "marked exposure")
    _close(ledger.turnover, turnover, "turnover")
    _close(ledger.nav, nav[:, j], "net wealth")
    dates = np.array([t[:8] for t in clock])
    eod = np.r_[dates[:-1] != dates[1:], True]
    end = nav[eod]
    day = end / np.vstack([np.ones(4), end[:-1]]) - 1
    n = record["annual_days"]
    daily = day[:, j]
    if record["ir"] is not None or "benchmark" in ledger or "benchmark_return" in record:
        raise ValueError("No reference series was supplied for portfolio IR")
    rf = record["risk_free"] / n
    high = np.maximum.accumulate(np.r_[1, end[:, j]])[1:]
    values = dict(
        annual_return=n * daily.mean(),
        closed_volume=closed.sum(),
        geometric_return=end[-1, j] ** (n / len(end)) - 1,
        max_drawdown=np.max((high - end[:, j]) / high),
        cumulative_pnl=end[-1, j] - 1,
        gross_return=end[-1, j + 2] - 1,
        buy_volume=flow[:, 0].sum(),
        sell_volume=flow[:, 1].sum(),
        end_exposure=path[-1, j, 4],
        turnover=turnover.mean(),
        intervals=len(clock),
        days=len(end),
    )
    if len(daily) > 1:
        values["annual_volatility"] = np.sqrt(n) * daily.std(ddof=1)
    elif record["annual_volatility"] is not None:
        raise ValueError("Undefined volatility must be null")
    if len(daily) > 1 and daily.std(ddof=1) > 0:
        values["return_to_volatility"] = np.sqrt(n) * daily.mean() / daily.std(ddof=1)
        values["sharpe"] = np.sqrt(n) * (daily.mean() - rf) / daily.std(ddof=1)
    elif record["sharpe"] is not None or record["return_to_volatility"] is not None:
        raise ValueError("Undefined Sharpe must be null")
    for k, value in values.items():
        _close(record[k], value, k, 1.0e-8)
    return float(np.max(abs(ledger.nav - nav[:, j])))


def verify(run, cfg, data, *, ref=None):
    """Fail closed on an incorrect run. The verifier does not refit models."""
    if ref is None:
        ref = reference(run.inputs(data), cfg["dataset"], cfg["optimization"])
    prices, times, mask, y, raw, risk = ref
    record = read_record(run, "evaluation.json")
    with h5py.File(run.predictions) as h:
        if any(h.attrs[k] != v for k, v in {**run.identity, "epoch": record["epoch"]}.items()):
            raise ValueError("Prediction identity mismatch")
        if not (
            np.array_equal(h["time"].asstr()[:], times)
            and np.array_equal(h["ticker"].asstr()[:], prices.symbols)
            and np.array_equal(h["symbol"][:], np.nonzero(mask)[1])
            and np.array_equal(h["offset"][:], np.r_[0, mask.sum(1).cumsum()])
        ):
            raise ValueError("Prediction key mismatch")
        predictions = np.full(mask.shape, np.nan)
        predictions[mask] = h["prediction"][:]
        if not np.isfinite(predictions[mask]).all():
            raise ValueError("Nonfinite scores")
    raw_gap = _forecasts(run, predictions, y, raw, times, record)
    slots = prices.times.searchsorted(times)
    slots = slots[slots < len(prices.times) - 1]
    with h5py.File(run.weights) as h:
        if not (
            np.array_equal(h["time"].asstr()[:], prices.times[slots])
            and np.array_equal(h["ticker"].asstr()[:], prices.symbols)
            and np.array_equal(h["execution_time"].asstr()[:], prices.times[slots + 1])
        ):
            raise ValueError("Signal/fill timing differs")
        if (
            any(h.attrs[k] != v for k, v in {**run.identity, "epoch": record["epoch"]}.items())
            or h.attrs["price_grid"] != prices.fingerprint
            or {"l1_penalty": 0.0, **json.loads(h.attrs["optimization"])} != cfg["optimization"]
            or json.loads(h.attrs["backtest"]) != cfg["backtest"]
        ):
            raise ValueError("Weight settings or identity mismatch")
        equal, opt = h["equal"][:].astype(float), h["optimized"][:].astype(float)
    options = cfg["backtest"]
    path, holdings = _replay(prices, slots, equal, opt, options)
    gap = _allocation_gap(
        predictions[: len(slots)], equal, opt, risk[slots], cfg["optimization"], holdings
    )
    clock = prices.times[slots[0] + 1 :]
    errors = []
    for j, (name, stem) in enumerate([("backtest", "portfolio"), ("optimized", "optimized")]):
        item = read_record(run, name + ".json")
        if (
            item["protocol"] != "next-open-v2"
            or any(item[k] != v for k, v in options.items())
            or item["epoch"] != record["epoch"]
            or item["price_grid"] != prices.fingerprint
            or item["first_fill"] != clock[0]
            or item["last_mark"] != clock[-1]
            or (j and {"l1_penalty": 0.0, **item["optimization"]} != cfg["optimization"])
        ):
            raise ValueError("Ledger settings or epoch mismatch")
        errors.append(_check_ledger(run, stem, item, path, j, clock))
    return {
        **run.identity,
        "timestamps": len(times),
        "rebalances": len(slots),
        "normalization_gap": raw_gap,
        "max_objective_gap": gap,
        "max_nav_error": max(errors),
    }
