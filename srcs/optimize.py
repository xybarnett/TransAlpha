"""Dollar-neutral mean–variance allocation on one cross section at a time."""

import json
from functools import lru_cache, partial

import h5py
import numpy as np
import pandas as pd

from .backtest import returns, save_backtest, validate_options
from .config import reserve
from .data import Panel, split_file


def relative_variance(panel, lookback, floor):
    """Lag before rolling. Column j always represents the same ticker, even across gaps."""
    rows = panel.row_index
    observed = rows >= 0
    raw = np.full(rows.shape, np.nan)
    raw[observed] = panel.returns[rows[observed]]
    rolling = pd.DataFrame(raw).shift(1).rolling(lookback, min_periods=2).var()
    slots = panel.ends + panel.grid.shape[-1] - 1
    variance = rolling.iloc[slots].to_numpy(copy=True)
    # Cold starts take the median risk. A wholly unknown cross section has equal risk.
    scale = pd.DataFrame(variance).where(variance > 0).median(axis=1).to_numpy()
    variance[~np.isfinite(scale)] = np.nan
    variance /= scale[:, None]
    variance[~np.isfinite(variance)] = 1.0
    return np.maximum(variance, floor)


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
    x = size.value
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


def optimize(run, cfg, data):
    """Compare allocations with identical scores, timestamps, fees and liquidation."""
    options = cfg["backtest"]
    params = cfg["optimization"]
    validate_optimizer(params)
    if options["horizon_bars"] != 1:
        raise ValueError("Optimization requires one-bar returns. Confirm --horizon-bars 1")
    reserve(run.weights, run.metrics / "optimized.json", run.metrics / "optimized.csv.gz")
    temp = run.weights.with_suffix(".tmp")
    reserve(temp)
    try:
        with h5py.File(run.predictions) as scores, h5py.File(temp, "x") as out:
            if any(scores.attrs[k] != v for k, v in run.identity.items()):
                raise ValueError("Prediction identity differs from requested run")
            epoch = int(scores.attrs["epoch"])
            spec = json.loads(scores.attrs["dataset"])
            validate_options(options, spec)
            out.attrs.update(
                **scores.attrs, optimization=json.dumps(params), backtest=json.dumps(options)
            )
            scores.copy("time", out)
            scores.copy("ticker", out)
            with Panel(split_file(run.inputs(data), "test"), dataset=spec) as panel:
                risk = relative_variance(panel, params["lookback"], params["variance_floor"])
                solve = partial(allocate, risk_by_time=risk, options=params)
                for strategy in ("equal", "optimized"):
                    matrix = out.create_dataset(
                        strategy,
                        shape=risk.shape,
                        dtype="f4",
                        chunks=(min(64, len(panel)), len(panel.symbols)),
                        compression="gzip",
                        compression_opts=1,
                        shuffle=True,
                    )
                    pnl = returns(
                        panel,
                        scores,
                        1,
                        options["cost_bps"],
                        options["cost_mode"],
                        optimizer=solve if strategy == "optimized" else None,
                        weights=matrix,
                    )
                    if strategy == "equal":
                        save_backtest(run, options, epoch, pnl, reuse=True)
        temp.replace(run.weights)
    finally:
        temp.unlink(missing_ok=True)
    save_backtest(run, options, epoch, pnl, optimization=params)
    print(f"Saved both weight matrices to {run.weights}")
