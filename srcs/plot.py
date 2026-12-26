"""Streaming Pearson correlation, heatmap and hierarchical clustering."""

from contextlib import ExitStack

import h5py
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from .config import Run, reserve
from .data import BLOCK_ROWS


def correlations(sources):
    """Combine centered block products without building an observations-by-model table."""
    first = sources[0]
    for other in sources[1:]:
        for key in ("time", "ticker", "offset"):
            if not np.array_equal(first[key][:], other[key][:]):
                raise ValueError(f"Mismatched {key} coverage")
    total = 0
    mean = np.zeros(len(sources))
    product = np.zeros((len(sources), len(sources)))
    for start in range(0, len(first["prediction"]), BLOCK_ROWS):
        sl = slice(start, start + BLOCK_ROWS)
        ids = first["symbol"][sl]
        if any(not np.array_equal(ids, h["symbol"][sl]) for h in sources[1:]):
            raise ValueError("Stock keys differ between models")
        values = np.array([h["prediction"][sl] for h in sources], dtype=float)
        block = values.mean(axis=1)
        delta = block - mean
        n = values.shape[1]
        values -= block[:, None]
        product += values @ values.T + np.outer(delta, delta) * (total * n / (total + n))
        mean += delta * (n / (total + n))
        total += n
    scale = np.sqrt(product.diagonal())
    if not np.isfinite(scale).all() or (scale == 0).any():
        raise ValueError("Predictions must be finite and nonconstant")
    return np.clip(product / np.outer(scale, scale), -1, 1)


def plot(run, models):
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ValueError("Install the plots extra with pip install '.[plots]'") from exc
    if len(set(models)) != len(models) or len(models) < 2:
        raise ValueError("Select two or more distinct models")
    heat = run.plots / "heatmap.pdf"
    tree = run.plots / "dendrogram.pdf"
    csv = run.comparison
    reserve(heat, tree, csv)
    with ExitStack() as stack:
        sources = []
        for model in models:
            item = Run(run.root, run.market, model, run.seed)
            h = stack.enter_context(h5py.File(item.predictions))
            if any(h.attrs[k] != v for k, v in item.identity.items()):
                raise ValueError(f"Prediction identity mismatch for {model}")
            sources.append(h)
        corr = correlations(sources)
    distance = 1 - corr
    np.fill_diagonal(distance, 0)
    z = linkage(squareform(distance, checks=False), method="average")
    size = max(6, len(models) * 0.56)
    fig = Figure(figsize=(size + 2, size), layout="constrained")
    ax = fig.subplots()
    order = dendrogram(
        z, orientation="right", labels=models, ax=ax, above_threshold_color="#163455"
    )["leaves"]
    ax.set_title(f"{run.market.upper()} · Average linkage", loc="left", fontweight="bold")
    ax.set_xlabel("1 − Pearson correlation")
    fig.savefig(tree)
    fig = Figure(figsize=(size + 1, size), layout="constrained")
    ax = fig.subplots()
    labels = [models[i] for i in order]
    image = ax.imshow(corr[np.ix_(order, order)], vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(models)), labels, rotation=65, ha="right")
    ax.set_yticks(range(len(models)), labels)
    ax.set_title(f"{run.market.upper()} · Prediction correlation", loc="left", fontweight="bold")
    fig.colorbar(image, ax=ax, shrink=0.75)
    fig.savefig(heat)
    pd.DataFrame(corr, index=models, columns=models).to_csv(csv)
    print(f"Saved {heat} and {tree}")
