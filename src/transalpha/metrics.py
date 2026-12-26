"""Uniform forecasting and portfolio metrics for the corrected pipeline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _ratio(mean, std):
    return float(mean / std) if std > 0 and np.isfinite(std) else None


def ic_series(frame):
    """Pearson and tie-aware Spearman correlations within each timestamp."""
    time = frame["time"]
    xy = frame[["target", "prediction"]].astype(float)

    def pearson(data):
        centered = data - data.groupby(time).transform("mean")
        cov = (centered.target * centered.prediction).groupby(time).sum()
        ss = (centered**2).groupby(time).sum()
        denominator = np.sqrt(ss.target * ss.prediction)
        return cov / denominator.where(denominator > 0)

    return pd.DataFrame({"ic": pearson(xy), "rank_ic": pearson(xy.groupby(time).rank())})


def portfolio(frame, cost_bps=0.0):
    """Equal-weight long/short halves. Ties at the median stay flat."""
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and nonnegative")
    data = frame.pivot(index="time", columns="ticker", values=["prediction", "raw"]).sort_index()
    p = data.prediction.to_numpy(dtype=float)
    raw = data.raw.to_numpy(dtype=float)
    mid = np.nanmedian(p, axis=1, keepdims=True)
    high, low = p > mid, p < mid
    weights = 0.5 * (
        high / np.maximum(1, high.sum(1, keepdims=True))
        - low / np.maximum(1, low.sum(1, keepdims=True))
    )
    weights[~(high.any(1) & low.any(1))] = 0
    # Changes in target weights, with initial entry and final liquidation.
    traded = np.abs(np.diff(weights, axis=0, prepend=0.0)).sum(1)
    traded[-1] += np.abs(weights[-1]).sum()
    gross = np.nansum(weights * raw, axis=1)
    return pd.DataFrame(
        {
            "gross": gross,
            "net": gross - traded * cost_bps / 10000,
            "benchmark": np.nanmean(raw, axis=1),
            "turnover": traded / 2,
        },
        index=data.index,
    )


def summarize(frame, *, backtest=False, cost_bps=0.0, annual_days=242, risk_free=0.02):
    if annual_days <= 0 or not np.isfinite(risk_free) or risk_free <= -1:
        raise ValueError("Invalid annualization or risk-free rate")
    if frame.empty or not np.isfinite(frame[["target", "raw", "prediction"]]).all().all():
        raise ValueError("Expected finite observations")
    ic = ic_series(frame)
    metrics = {"rows": len(frame), "intervals": len(ic), "days": len(set(ic.index.str[:8]))}
    for name in ic:
        valid = ic[name].dropna()
        metrics[name + "_count"] = len(valid)
        metrics[name] = float(valid.mean()) if len(valid) else None
        metrics[name + "_std"] = float(valid.std()) if len(valid) > 1 else None
        metrics[name + "ir"] = _ratio(valid.mean(), valid.std())
    if not backtest:
        return metrics, ic
    pnl = portfolio(frame, cost_bps)
    daily = (1 + pnl[["net", "benchmark"]]).groupby(pnl.index.str[:8]).prod() - 1
    active = daily.net - daily.benchmark
    excess = daily.net - ((1 + risk_free) ** (1 / annual_days) - 1)
    wealth = np.r_[1.0, (1 + daily.net).cumprod()]
    metrics.update(
        {
            "cost_bps": cost_bps,
            "annual_days": annual_days,
            "risk_free": risk_free,
            "annual_return": float(daily.net.mean() * annual_days),
            "sharpe": _ratio(excess.mean() * np.sqrt(annual_days), excess.std()),
            "ir": _ratio(active.mean() * np.sqrt(annual_days), active.std()),
            "max_drawdown": float((1 - wealth / np.maximum.accumulate(wealth)).max()),
            "turnover": float(pnl.turnover.mean()),
        }
    )
    return metrics, ic.join(pnl)


def save(frame, out, **options):
    out = Path(out)
    metrics, intervals = summarize(frame, **options)
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out / "predictions.csv.gz", index=False)
    intervals.to_csv(out / "intervals.csv")
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n")
    print(report)
    print(f"Saved evaluation to {out}")


def compare(paths, out):
    """Align model predictions on exact stock and time keys before plotting."""
    from matplotlib.figure import Figure
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform

    values = {}
    for path in paths:
        label = path.parent.name if path.name == "evaluation" else path.name
        if label in values:
            raise ValueError("Provide runs with unique directory names")
        table = pd.read_csv(path / "predictions.csv.gz", dtype={"ticker": str, "time": str})
        values[label] = table.set_index(["time", "ticker"], verify_integrity=True).prediction
    df = pd.concat(values, axis=1)
    if len(values) < 2 or df.isna().any().any() or (df.std() == 0).any():
        raise ValueError("Need at least two nonconstant runs with identical stock/time coverage")
    corr = df.corr()
    distance = np.clip(1 - corr.to_numpy(), 0, 2)
    tree = linkage(squareform(distance, checks=False), method="average")
    out.mkdir(parents=True, exist_ok=False)
    corr.to_csv(out / "correlations.csv")
    size = max(7, len(values) * 0.55)
    fig = Figure(figsize=(size * 1.8, size), layout="constrained")
    left, right = fig.subplots(1, 2)
    order = dendrogram(tree, orientation="right", labels=list(values), ax=right)["leaves"]
    names = corr.columns[order]
    image = left.imshow(corr.loc[names, names], vmin=-1, vmax=1, cmap="RdBu_r")
    left.set_xticks(range(len(names)), names, rotation=70, ha="right")
    left.set_yticks(range(len(names)), names)
    left.set_title("Prediction correlation")
    fig.colorbar(image, ax=left, shrink=0.7)
    right.set_xlabel("Average linkage distance (1 − correlation)")
    fig.savefig(out / "comparison.pdf")
