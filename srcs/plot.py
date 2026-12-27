"""Streaming Pearson correlation, heatmap and hierarchical clustering."""

from contextlib import ExitStack

import h5py
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from .config import Run, reserve
from .data import BLOCK_ROWS
from .style import LABELS, axes_style, figure, market_name, output_paths, render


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


def _similarity_figure(n, theme):
    """Use a common page size for the matrix and its matching clustering tree."""
    size = max(6, n * 0.57 + 1.7)
    return figure(size + 1, size, theme, layout="constrained")


def _tree(z, labels, title, theme):
    fig = _similarity_figure(len(labels), theme)
    ax = fig.subplots()
    axes_style(ax, theme)
    ax.grid(False)
    dendrogram(
        z,
        orientation="right",
        labels=labels,
        ax=ax,
        link_color_func=lambda _: theme.accent,
        leaf_font_size=11,
    )
    ax.invert_yaxis()
    ax.set_title(
        title + "   /   Average linkage",
        loc="left",
        fontfamily="DejaVu Serif",
        fontweight="bold",
        color=theme.ink,
        pad=16,
        fontsize=15,
    )
    ax.set_xlabel("Distance     1 − Pearson correlation", color=theme.muted, labelpad=10)
    ax.grid(axis="x", color=theme.rule, lw=0.65)
    ax.tick_params(axis="y", colors=theme.ink, pad=7)
    return fig


def _heatmap(corr, labels, title, theme):
    from matplotlib.colors import LinearSegmentedColormap

    n = len(labels)
    fig = _similarity_figure(n, theme)
    ax = fig.subplots()
    cmap = LinearSegmentedColormap.from_list("correlation", [theme.amber, theme.band, theme.blue])
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap=cmap)
    ticks = range(n)
    ax.set_xticks(ticks, labels, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(ticks, labels)
    ax.tick_params(colors=theme.ink, length=0, pad=7)
    ax.set_title(
        title + "   /   Prediction correlation",
        loc="left",
        fontfamily="DejaVu Serif",
        fontweight="bold",
        color=theme.ink,
        pad=15,
        fontsize=15,
    )
    ax.spines[:].set_visible(False)
    for i, j in np.ndindex(corr.shape):
        v = corr[i, j]
        rgb = np.asarray(cmap((v + 1) / 2)[:3])
        luminance = (((rgb + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]
        ax.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=9 if n < 13 else 8.2,
            color="#09101b" if luminance > 0.19 else "white",
        )
    scale = fig.colorbar(image, ax=ax, shrink=0.75, aspect=30)
    scale.set_label("Pearson correlation", color=theme.muted)
    scale.ax.tick_params(colors=theme.muted)
    scale.outline.set_visible(False)
    return fig


def plot(run, models):
    if len(set(models)) != len(models) or len(models) < 2:
        raise ValueError("Select two or more distinct models")
    heat = run.plots / "heatmap.pdf"
    tree = run.plots / "dendrogram.pdf"
    csv = run.comparison
    reserve(*output_paths(heat), *output_paths(tree), csv)
    corr = comparison([Run(run.root, run.market, model, run.seed) for model in models])
    draw_correlations(corr, models, run.market, heat, tree)
    pd.DataFrame(corr, index=models, columns=models).to_csv(csv)
    print(f"Saved {heat} and {tree} in PDF and PNG formats")


def comparison(items, reference=None):
    with ExitStack() as stack:
        sources = []
        for item in items:
            h = stack.enter_context(h5py.File(item.predictions))
            if any(h.attrs[k] != v for k, v in item.identity.items()):
                raise ValueError(f"Prediction identity mismatch for {item.model}")
            sources.append(h)
        if reference is not None:
            for key in ("time", "ticker", "offset", "symbol"):
                if not np.array_equal(reference[key][:], sources[0][key][:]):
                    raise ValueError(f"Mismatched {key} between seeds")
        return correlations(sources)


def draw_correlations(corr, models, market, heat, tree):
    distance = 1 - corr
    np.fill_diagonal(distance, 0)
    z = linkage(squareform(distance, checks=False), method="average")
    labels = [LABELS.get(model, model) for model in models]
    title = market_name(market)
    order = dendrogram(z, no_plot=True)["leaves"]
    aligned = corr[np.ix_(order, order)]
    render(tree, lambda theme: _tree(z, labels, title, theme))
    render(heat, lambda theme: _heatmap(aligned, [labels[i] for i in order], title, theme))
