"""Compound net returns per seed before comparing models and portfolio rules."""

import numpy as np
import pandas as pd

from .style import LABELS, STRATEGIES, axes_style, fee_label, figure, heading, market_name, render

# Keep model encodings fixed across panels and across subsets.
_COLORS = {
    "dlinear": ("#40669d", "#97b8fd"),
    "rlinear": ("#6c6b80", "#c6becf"),
    "tide": ("#a37202", "#f5cd69"),
    "gru": ("#9b5199", "#e69edc"),
    "deepar": ("#6d843d", "#bad582"),
    "tcn": ("#bd582c", "#ffa269"),
    "timesnet": ("#558382", "#80c4bc"),
    "informer": ("#317fb5", "#61c9f2"),
    "autoformer": ("#bb4281", "#fd89af"),
    "patchtst": ("#7971c5", "#b6a5ff"),
    "pyraformer": ("#45834e", "#77d293"),
    "crossformer": ("#ab3d3f", "#fa8882"),
    "fedformer": ("#4d64cb", "#8598ef"),
    "itransformer": ("#954f34", "#d69d7a"),
    "modern_tcn": ("#78833f", "#c5d59b"),
}


def _axis(ax, theme, dates):
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    axes_style(ax, theme)
    ax.axhline(0, color=theme.muted, lw=0.85)
    if len(dates) > 1:
        ax.set_xlim(dates[0], dates[-1])
    if dates[0].year == dates[-1].year and (dates[-1] - dates[0]).days >= 240:
        ticks = dates[~dates.month.duplicated()]
        ax.set_xticks(date2num(ticks), ticks.strftime("%b"))
    else:
        locator = AutoDateLocator(minticks=2, maxticks=6)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(6))


def _label_heights(values):
    """Stagger line labels vertically, keeping endpoints in their original order."""
    gap = min(0.069, 0.92 / len(values))
    low = 0.03
    for i, v in enumerate(values):
        high = 0.97 - gap * (len(values) - 1 - i)
        y = np.clip(v, low, high)
        yield y
        low = y + gap


def mean_paths(daily, models, strategy, *, gross=False):
    selected = daily[(daily.strategy == strategy) & daily.model.isin(models)]
    paths = selected.pivot(
        index="date", columns=["model", "seed"], values="gross_return" if gross else "daily_return"
    )
    if not paths.index.is_monotonic_increasing:
        raise ValueError("Dates must be increasing")
    if paths.isna().any().any() or len(paths.columns) != len(models) * daily.seed.nunique():
        raise ValueError("Incomplete model, seed or date coverage for P&L comparison")
    paths = (1 + paths).cumprod() - 1
    paths.index = pd.to_datetime(paths.index.astype(str), format="%Y%m%d")
    return paths.T.groupby(level="model").mean().T[models]


def _comparison(paths, settings, strategy, theme, *, gross=False, selection=None):
    basis = "gross" if gross else "net"
    cost = "Before transaction costs" if gross else fee_label(settings)
    fig = figure(12.5, max(6.95, 2.3 + len(paths.columns) * 0.34), theme)
    method = STRATEGIES[strategy]
    if strategy == "optimized" and (kappa := settings.get("optimization", {}).get("l1_penalty")):
        method += f"   ·   L1 penalty {kappa:g}"
    heading(
        fig,
        theme,
        f"{market_name(settings['market'])}   /   {method}   ·   Cumulative {basis} P&L",
        f"{paths.index[0]:%b %Y} – {paths.index[-1]:%b %Y}     ·     Mean of {len(settings['seeds'])} daily equity curves     ·     50% long / 50% short"
        + (f"     ·     {selection}" if selection else ""),
    )
    # Anchor the curve at the initial capital immediately before the first fill.
    initial = pd.Timestamp(settings["test_period"][0])
    if initial < paths.index[0]:
        paths = paths.copy()
        paths.loc[initial] = 0.0
        paths = paths.sort_index()
    ax = fig.add_axes([0.091, 0.15, 0.618, 0.655])
    _axis(ax, theme, paths.index)
    endpoints = paths.iloc[-1].sort_values(kind="stable")
    styles = {}
    for name in paths:
        highlight = name == "transalpha"
        color = _COLORS[name][int(theme.dark)] if name in _COLORS else theme.accent
        dash = (
            "--"
            if name
            in ("gru", "informer", "pyraformer", "rlinear", "tcn", "fedformer", "modern_tcn")
            else "-"
        )
        styles[name] = color, dash
        ax.plot(
            paths.index,
            paths[name],
            color=color,
            ls=dash,
            lw=2.5 if highlight else 1.35,
            zorder=4 if highlight else 2,
            alpha=1 if highlight else 0.92,
        )
    y0, y1 = ax.get_ylim()
    # Connect each curve to a fixed-precision final value, without a separate color key.
    anchors = (endpoints - y0) / (y1 - y0)
    for (model, y), target in zip(anchors.items(), _label_heights(anchors)):
        color, dash = styles[model]
        ax.plot(
            [1, 1.075],
            [y, target],
            lw=0.7,
            color=color,
            alpha=0.85,
            clip_on=False,
            transform=ax.transAxes,
        )
        ax.plot(
            [1.08, 1.113],
            [target, target],
            ls=dash,
            color=color,
            lw=1.8,
            clip_on=False,
            transform=ax.transAxes,
        )
        attrs = dict(
            transform=ax.transAxes,
            va="center",
            fontsize=10.1,
            weight="bold" if model == "transalpha" else "normal",
            color=theme.accent if model == "transalpha" else theme.ink,
        )
        ax.text(1.125, target, LABELS.get(model, model), **attrs)
        ax.text(1.40, target, f"{endpoints[model]:,.2%}", ha="right", **attrs)
    for x, title, align in ((1.125, "MODEL", "left"), (1.40, "FINAL P&L", "right")):
        ax.text(
            x,
            1.05,
            title,
            transform=ax.transAxes,
            fontsize=8.5,
            weight="bold",
            color=theme.muted,
            ha=align,
        )
    fig.text(
        0.047,
        0.035,
        f"Simulation    /    Full rebalance at the next open    ·    {cost}    ·    Assumes available shorts and intraday resale.",
        fontsize=10,
        color=theme.muted,
    )
    return fig


def _individual(panel, model, market, theme):
    fig = figure(10, 5.5, theme)
    heading(
        fig,
        theme,
        f"{market_name(market)}   /   {LABELS.get(model, model)}",
        "Cumulative net P&L    ·    Lines show means and shading spans the seed range",
    )
    ax = fig.add_axes([0.112, 0.17, 0.842, 0.63])
    for strategy, color in zip(STRATEGIES, (theme.blue, theme.accent)):
        data = panel[panel.strategy == strategy].pivot(
            index="date", columns="seed", values="cumulative_pnl"
        )
        dates = pd.to_datetime(data.index.astype(str), format="%Y%m%d")
        ax.fill_between(dates, data.min(axis=1), data.max(axis=1), color=color, alpha=0.14, lw=0)
        ax.plot(dates, data.mean(axis=1), color=color, label=STRATEGIES[strategy], lw=1.8)
    _axis(ax, theme, dates)
    ax.legend(frameon=False, loc="best", ncols=2, labelcolor=theme.ink)
    fig.text(
        0.047,
        0.035,
        "Simulation    /    Full rebalance at the next open. Unrestricted shorting and intraday trading assumed.",
        color=theme.muted,
    )
    return fig


def draw_pnl(daily, main, settings, plots):
    for strategy in STRATEGIES:
        for gross in (False, True):
            paths = mean_paths(daily, main, strategy, gross=gross)
            prefix = "pnl_gross" if gross else "pnl"
            render(
                plots / f"{prefix}_{strategy}.png",
                lambda theme: _comparison(paths, settings, strategy, theme, gross=gross),
            )
    for model, panel in daily.groupby("model", sort=False):
        render(
            plots / "pnl" / f"{model}.png",
            lambda theme: _individual(panel, model, settings["market"], theme),
        )
