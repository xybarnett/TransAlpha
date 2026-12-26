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


NAVY = "#15344f"
JADE = "#006b63"
SLATE = "#4f677c"
LABELS = {
    "transalpha": "TransAlpha",
    "transalpha_no_csd": "No CSD",
    "transalpha_no_temporal": "No TAG",
    "transalpha_no_pooling": "No SP",
    "dlinear": "DLinear",
    "rlinear": "RLinear",
    "tide": "TiDE",
    "gru": "GRU",
    "deepar": "DeepAR",
    "tcn": "TCN",
    "timesnet": "TimesNet",
    "modern_tcn": "ModernTCN",
    "informer": "Informer",
    "autoformer": "Autoformer",
    "patchtst": "PatchTST",
    "pyraformer": "Pyraformer",
    "crossformer": "Crossformer",
    "itransformer": "iTransformer",
    "fedformer": "FEDformer",
}


def _figure(width, height):
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ValueError("Install the plots extra with pip install '.[plots]'") from exc
    return Figure(figsize=(width, height), layout="constrained", facecolor="white")


def _market(market):
    return "CSI " + market[3:] if market.startswith("csi") else market.replace("_", " ").title()


def result_table(frame, settings, path):
    """Render the nine evaluation and trading columns in the order of IJCAI Table 3."""
    from .report import FORECAST, PORTFOLIO

    cols = [*FORECAST, *PORTFOLIO]
    labels = ["IC", "Rank IC", "ICIR", "Rank ICIR", "AR", "IR", "Sharpe", "MDD", "Turnover"]
    lower = {"max_drawdown", "turnover"}
    n = len(frame)
    fig = _figure(14, 2.65 + n * 0.43)
    ax = fig.subplots()
    ax.set(xlim=(0, 11.1), ylim=(n + 1.7, -4.05))
    ax.set_axis_off()

    def text(x, y, s, color=NAVY, bold=False, size=11, align="center"):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=align,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    text(
        0.15,
        -3.15,
        f"{_market(settings['market'])}    /    Forecasts and portfolio simulation",
        size=18,
        bold=True,
        align="left",
    )
    begin, end = settings["test_period"]
    sample = (
        f"Mean of {len(settings['seeds'])} seeds"
        if "seeds" in settings
        else f"Seed {settings['seed']}"
    )
    period = f"{pd.Timestamp(begin):%b %Y} – {pd.Timestamp(end):%b %Y}"
    text(
        0.15,
        -2.33,
        f"{period}    ·    {settings['rows']:,} predictions    ·    {settings['intervals']:,} cross sections    ·    "
        f"{settings['days']} days    ·    {sample}",
        SLATE,
        size=11,
        align="left",
    )
    ax.axhspan(-1.55, 0, color=NAVY)
    text(0.15, -0.5, "Model", "white", True, align="left")
    text(4, -1.12, "PREDICTIVE POWER", "#91c5f3", True, 9)
    text(8.5, -1.12, "PORTFOLIO", "#87e8d1", True, 9)
    for j, label in enumerate(labels):
        text(2.5 + j, -0.48, label, "white", True, 10)
    for i, (model, row) in enumerate(frame.iterrows()):
        if i % 2 == 0:
            ax.axhspan(i, i + 1, color="#f0f5f9")
        text(0.15, i + 0.5, LABELS.get(model, model), bold=True, align="left")
        for j, col in enumerate(cols):
            v = row[col]
            if pd.isna(v):
                text(2.5 + j, i + 0.5, "—", SLATE)
                continue
            best = v == (frame[col].min() if col in lower else frame[col].max())
            if best:
                ax.fill_between([2.04 + j, 2.96 + j], i + 0.08, i + 0.92, color="#cff3e9")
            fmt = ".1%" if col in {"annual_return", *lower} else ".4f" if col in FORECAST else ".3f"
            text(2.5 + j, i + 0.5, format(v, fmt), JADE if best else NAVY, best)
    ax.vlines(6, 0, n, colors="#cad8e3", lw=1)
    ax.hlines(n, 0.05, 11.05, colors="#cad8e3", lw=1)
    fees = "on exits" if settings["cost_mode"] == "closed" else "on all trades"
    text(
        0.15,
        n + 0.56,
        f"{settings['horizon_bars']}-bar horizon    ·    {settings['cost_bps']:g} bps {fees}    ·    "
        f"{settings['annual_days']} trading days per year    ·    Label overlap could inflate returns",
        SLATE,
        size=10,
        align="left",
    )
    text(
        0.15,
        n + 1.19,
        "Green marks the highest value, except for drawdown and turnover where lower is better.",
        JADE,
        size=10,
        align="left",
    )
    fig.savefig(path, dpi=170)


def _save(fig, path):
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=170)


def _tree(z, labels, title, path):
    fig = _figure(9, max(4.5, len(labels) * 0.47 + 1.3))
    ax = fig.subplots()
    order = dendrogram(
        z,
        orientation="right",
        labels=labels,
        ax=ax,
        link_color_func=lambda _: JADE,
        leaf_font_size=11,
    )["leaves"]
    ax.invert_yaxis()
    ax.set_title(
        title + "    /    Average linkage", loc="left", fontweight="bold", color=NAVY, pad=16
    )
    ax.set_xlabel("Distance  ·  1 − Pearson correlation", color=SLATE, labelpad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe5ed", lw=0.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=NAVY, pad=7)
    _save(fig, path)
    return order


def _heatmap(corr, labels, title, path):
    n = len(labels)
    size = max(6, n * 0.56 + 1.7)
    fig = _figure(size + 1, size)
    ax = fig.subplots()
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu")
    ticks = range(n)
    ax.set_xticks(ticks, labels, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(ticks, labels)
    ax.tick_params(colors=NAVY, length=0, pad=7)
    ax.set_title(
        title + "    /    Prediction correlation", loc="left", fontweight="bold", color=NAVY, pad=15
    )
    ax.spines[:].set_visible(False)
    for i, j in np.ndindex(corr.shape):
        v = corr[i, j]
        ax.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=9 if n < 13 else 8,
            color="white" if abs(v) > 0.60 else NAVY,
        )
    scale = fig.colorbar(image, ax=ax, shrink=0.75, aspect=30)
    scale.set_label("Pearson correlation", color=SLATE)
    scale.outline.set_visible(False)
    _save(fig, path)


def plot(run, models):
    if len(set(models)) != len(models) or len(models) < 2:
        raise ValueError("Select two or more distinct models")
    heat = run.plots / "heatmap.pdf"
    tree = run.plots / "dendrogram.pdf"
    csv = run.comparison
    reserve(heat, tree, heat.with_suffix(".png"), tree.with_suffix(".png"), csv)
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
    title = _market(market)
    labels = [LABELS.get(model, model) for model in models]
    order = _tree(z, labels, title, tree)
    _heatmap(corr[np.ix_(order, order)], [labels[i] for i in order], title, heat)


def _curve(ax, panel, name, compact):
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    ax.set_title(LABELS.get(name, name), loc="left", color=NAVY, weight="bold", pad=9)
    for method, label, color in (
        ("equal", "Equal weight", "#435CAF"),
        ("optimized", "CVXPY", JADE),
    ):
        data = panel[panel.strategy == method].pivot(
            index="date", columns="seed", values="cumulative_pnl"
        )
        dates = pd.to_datetime(data.index, format="%Y%m%d")
        if not compact:
            ax.fill_between(
                dates, data.min(axis=1), data.max(axis=1), color=color, alpha=0.11, lw=0
            )
        ax.plot(dates, data.mean(axis=1), color=color, label=label, lw=1.5 if compact else 2)
    ax.axhline(0, color=SLATE, lw=0.7, zorder=0)
    if dates[0].year == dates[-1].year and (dates[-1] - dates[0]).days >= 240:
        ticks = dates[np.linspace(0, len(dates) - 1, 4 if compact else 7, dtype=int)]
        ax.set_xticks(ticks, ticks.strftime("%b"))
    else:
        locator = AutoDateLocator(minticks=2, maxticks=4 if compact else 9)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator, show_offset=False))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(4 if compact else 6))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce6ee", lw=0.6)
    ax.tick_params(length=0, colors=SLATE, pad=5, labelsize=9 if compact else 10)
    ax.margins(x=0.01)


def draw_pnl(daily, main, settings, plots):
    """Compound each seed independently, then show the arithmetic mean by date."""
    folder = plots / "pnl"
    folder.mkdir()
    market = _market(settings["market"])
    n = len(settings["seeds"])
    begin, end = settings["test_period"]
    period = f"{pd.Timestamp(begin):%b %Y} – {pd.Timestamp(end):%b %Y}"
    sample = f"{n} seeds" if n > 1 else "1 seed"
    title = f"{market}   /   Simulated net P&L   ·   {period}   ·   {sample}"
    for model, panel in daily.groupby("model", sort=False):
        fig = _figure(8, 4)
        ax = fig.subplots()
        _curve(ax, panel, model, False)
        fig.suptitle(title, color=NAVY, weight="bold", fontsize=14)
        ax.set_xlabel(
            "Mean and range across seeds. Overlapping returns could inflate compounded P&L.",
            color=SLATE,
            fontsize=9,
        )
        ax.legend(frameon=False, loc="upper left", ncols=2)
        _save(fig, folder / f"{model}.pdf")

    cols = min(4, len(main))
    rows = (len(main) + cols - 1) // cols
    fig = _figure(max(9, cols * 3.7), 1.2 + rows * 2.35)
    axes = fig.subplots(rows, cols, squeeze=False)
    for ax, model in zip(axes.flat, main):
        _curve(ax, daily[daily.model == model], model, True)
    for ax in list(axes.flat)[len(main) :]:
        ax.set_axis_off()
    fig.suptitle(title, color=NAVY, weight="bold", fontsize=15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=2,
        frameon=False,
        title="50% long  /  50% short    ·    Independent scales    ·    Label overlap could inflate compounded P&L",
        title_fontsize=10,
        fontsize=12,
    )
    _save(fig, plots / "pnl.pdf")
