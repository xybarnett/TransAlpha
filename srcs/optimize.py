"""Dollar-neutral mean–variance allocation on one cross section at a time."""

import json
from functools import lru_cache, partial

import h5py
import numpy as np
import pandas as pd

from .backtest import Execution, ledger, save_backtest, targets, validate_options
from .config import reserve


def relative_variance(close, lookback, floor):
    """At close t, use only observed close-to-close moves ending at or before t."""
    moves = pd.DataFrame(close).pct_change(fill_method=None)
    windows = moves.rolling(lookback, min_periods=2)
    # Rolling subtraction can leave a positive residue after the last distinct
    # move expires. A constant window must not enter the positive-variance median.
    var = windows.var().mask(windows.min().eq(windows.max()), 0.0)
    scale = var.where(var > 0).median(axis=1)
    relative = var.div(scale, axis=0).fillna(1.0)
    return np.maximum(relative.to_numpy(), floor)


@lru_cache(maxsize=32)
def _program(n_long, n_short, cap):
    """Reuse a parameterized quadratic program whenever the side sizes repeat."""
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ValueError("Install the portfolio extra with pip install '.[portfolio]'") from exc
    n = n_long + n_short
    size = cp.Variable(n)
    risk = cp.Parameter(n, nonneg=True)
    alpha = cp.Parameter(n)
    problem = cp.Problem(
        cp.Minimize(0.5 * (risk @ cp.square(size)) - alpha @ size),
        [size >= 0, size <= cap, cp.sum(size[:n_long]) == 0.5, cp.sum(size[n_long:]) == 0.5],
    )
    return problem, size, risk, alpha


def allocate(pred, ids, previous, high, low, index, *, risk_by_time, options):
    """Solve for unsigned sizes, then restore signs and zero absent and tied names."""
    cap = options["max_weight"]
    k = len(high)
    if min(k, len(low)) * cap < 0.5 - 1e-12:
        raise ValueError("Insufficient stocks for 50% per side. Increase --max-weight.")
    order = np.concatenate((high, low))
    chosen = ids[order]
    problem, size, risk, alpha = _program(k, len(low), cap)
    eta = options["turnover_penalty"]
    z = (pred - pred.mean()) / pred.std()
    # Expand the squared change in signed weights. Constant terms drop out.
    risk.value = options["risk_aversion"] * risk_by_time[index, chosen] + eta
    linear = z[order] + eta * previous[chosen]
    linear[k:] *= -1
    alpha.value = linear
    problem.solve(solver="CLARABEL", warm_start=True, enforce_dpp=True)
    if problem.status != "optimal":
        raise ValueError(f"Portfolio optimization failed with status {problem.status}")
    x = size.value.copy()
    if not np.isfinite(x).all() or x.min() < -1e-7 or x.max() > cap + 1e-7:
        raise ValueError("Solver returned invalid stock weights")
    x = np.clip(x, 0, cap)
    if max(abs(x[:k].sum() - 0.5), abs(x[k:].sum() - 0.5)) > 1e-6:
        raise ValueError("Solver failed the long/short exposure check")
    x[k:] *= -1
    positions = np.zeros_like(previous)
    positions[chosen] = x
    return positions


def validate_optimizer(options):
    if not np.isfinite(list(options.values())).all() or (
        options["lookback"] < 2
        or not 0 < options["max_weight"] <= 0.5
        or options["risk_aversion"] <= 0
        or options["turnover_penalty"] < 0
        or options["variance_floor"] <= 0
    ):
        raise ValueError(
            "Invalid portfolio lookback, cap, risk, turnover penalty or variance floor"
        )


def optimize(run, cfg, data, *, execution=None, risk=None):
    """Compare two target rules against the same observed price path."""
    options = cfg["backtest"]
    params = cfg["optimization"]
    validate_options(options)
    validate_optimizer(params)
    reserve(run.weights, run.metrics / "optimized.json", run.metrics / "optimized.csv.gz")
    if execution is None:
        execution = Execution.load(run.inputs(data), cfg["dataset"])
    if risk is None:
        risk = relative_variance(
            execution.prices.close, params["lookback"], params["variance_floor"]
        )
    inputs = execution.read(run)
    attrs = inputs[0]
    _program.cache_clear()
    solve = partial(allocate, risk_by_time=risk, options=params)
    temp = run.weights.with_suffix(".tmp")
    reserve(temp)
    try:
        with h5py.File(temp, "x") as out:
            out.attrs.update(
                **attrs,
                optimization=json.dumps(params),
                backtest=json.dumps(options),
                price_grid=execution.fingerprint,
            )
            out["time"] = execution.prices.times[execution.signals].astype("S15")
            out["execution_time"] = execution.prices.times[execution.signals + 1].astype("S15")
            out["ticker"] = execution.prices.symbols.astype("S")
            for name, allocator in (("equal", None), ("optimized", solve)):
                matrix = targets(execution, inputs, allocator)
                out.create_dataset(
                    name, data=matrix, compression="gzip", compression_opts=1, shuffle=True
                )
                pnl = ledger(execution, matrix, options)
                if name == "equal":
                    save_backtest(run, options, attrs["epoch"], pnl, execution, reuse=True)
        temp.replace(run.weights)
    finally:
        temp.unlink(missing_ok=True)
    save_backtest(run, options, attrs["epoch"], pnl, execution, optimization=params)
    print(f"Saved both weight matrices to {run.weights}")
