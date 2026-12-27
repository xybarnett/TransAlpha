"""Dollar-neutral mean–variance allocation on one cross section at a time."""

import json
from functools import lru_cache

import h5py
import numpy as np
import pandas as pd

from .backtest import Execution, cross_section, ledger, save_backtest, targets, validate_options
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
def _program(n_long, n_short, cap, kappa):
    """Reuse a parameterized quadratic program whenever the side sizes repeat."""
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ValueError("Install the portfolio extra with pip install '.[portfolio]'") from exc
    n = n_long + n_short
    size = cp.Variable(n)
    risk = cp.Parameter(n, nonneg=True)
    alpha = cp.Parameter(n)
    loss = 0.5 * (risk @ cp.square(size)) - alpha @ size
    held = None
    if kappa:
        # Off-universe or tied positions close regardless of the optimal sizes.
        # Their distance to the fixed zero target is constant in this problem.
        held = cp.Parameter(n)
        loss += (kappa / 2) * cp.norm1(size - held)
    problem = cp.Problem(
        cp.Minimize(loss),
        [size >= 0, size <= cap, cp.sum(size[:n_long]) == 0.5, cp.sum(size[n_long:]) == 0.5],
    )
    return problem, size, risk, alpha, held


def allocate(pred, ids, previous, holdings, high, low, index, *, risk_by_time, options):
    """Solve for unsigned sizes, then restore signs and zero absent and tied names."""
    cap = options["max_weight"]
    k = len(high)
    if min(k, len(low)) * cap < 0.5 - 1e-12:
        raise ValueError("Insufficient stocks for 50% per side. Increase --max-weight.")
    order = np.concatenate((high, low))
    chosen = ids[order]
    kappa = options["l1_penalty"]
    problem, size, risk, alpha, held = _program(k, len(low), cap, kappa)
    if held is not None:
        # Transform actual exposure into the same coordinates as unsigned size.
        # A short held on a newly long name remains negative in this frame.
        aligned = holdings[chosen]
        aligned[k:] *= -1
        held.value = aligned
    eta = options["turnover_penalty"]
    z = (pred - pred.mean()) / pred.std()
    # Expand the squared change in signed weights. Constant terms drop out.
    risk.value = options["risk_aversion"] * risk_by_time[index, chosen] + eta
    linear = z[order] + eta * previous[chosen]
    linear[k:] *= -1
    alpha.value = linear
    if kappa:
        for tol in (1e-10, 1e-9):
            problem.solve(
                solver="CLARABEL",
                warm_start=tol == 1e-10,
                enforce_dpp=True,
                tol_gap_abs=tol,
                tol_gap_rel=tol,
                tol_feas=tol,
            )
            if problem.status == "optimal":
                break
    else:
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
        or options["l1_penalty"] < 0
        or options["variance_floor"] <= 0
    ):
        raise ValueError(
            "Invalid portfolio lookback, cap, risk, turnover penalty, L1 penalty or variance floor"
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
            matrix = targets(execution, inputs)
            storage = dict(compression="gzip", compression_opts=1, shuffle=True)
            out.create_dataset("equal", data=matrix, **storage)
            equal = ledger(execution, matrix, options)

            # Reuse the buffer. Each decision can see only the last saved target
            # and the actual holdings passed in by the sequential ledger.
            matrix.fill(0)

            def decide(order, slot, holdings):
                pred, ids, high, low = cross_section(inputs, order)
                if not len(high) or not len(low):
                    return np.zeros_like(holdings)
                previous = matrix[order - 1].astype(float) if order else np.zeros_like(holdings)
                return allocate(
                    pred,
                    ids,
                    previous,
                    holdings,
                    high,
                    low,
                    slot,
                    risk_by_time=risk,
                    options=params,
                )

            pnl = ledger(execution, matrix, options, decide=decide)
            out.create_dataset("optimized", data=matrix, **storage)
            save_backtest(run, options, attrs["epoch"], equal, execution, reuse=True)
        temp.replace(run.weights)
    finally:
        temp.unlink(missing_ok=True)
    save_backtest(run, options, attrs["epoch"], pnl, execution, optimization=params)
    print(f"Saved both weight matrices to {run.weights}")
