"""Cross-sectional metrics, computed one timestamp at a time."""

import numpy as np
from scipy.stats import rankdata


def ratio(mean, std):
    return float(mean / std) if std > 0 and np.isfinite(std) else None


def correlations(prediction, target):
    def pearson(a, b):
        a = a - a.mean()
        b = b - b.mean()
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        return float(a @ b / denominator) if denominator else np.nan

    return (
        pearson(prediction.astype(float), target.astype(float)),
        pearson(rankdata(prediction), rankdata(target)),
    )


def summarize(intervals):
    metrics = {
        "rows": int(intervals.stocks.sum()),
        "intervals": len(intervals),
        "days": len(set(intervals.index.str[:8])),
    }
    for name in ("ic", "rank_ic"):
        valid = intervals[name].dropna()
        metrics[name + "_count"] = len(valid)
        metrics[name] = float(valid.mean()) if len(valid) else None
        metrics[name + "_std"] = float(valid.std()) if len(valid) > 1 else None
        metrics[name + "ir"] = ratio(valid.mean(), valid.std())
    return metrics
