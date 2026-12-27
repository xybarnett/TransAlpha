"""Benchmark and ablation tables share column definitions and ranking rules."""

import pandas as pd

from .report import FORECAST, PORTFOLIO
from .style import ABLATION_ORDER, LABELS, SERIF, STRATEGIES, fee_label, figure, market_name, render

COLUMNS = (*FORECAST, "annual_return", "return_to_volatility", "sharpe", "max_drawdown", "turnover")
HEADINGS = (
    "IC",
    "Rank IC",
    "ICIR",
    "Rank ICIR",
    "AR",
    "AR/Vol",
    "Sharpe",
    "MDD",
    "Turnover",
)
PORTFOLIO_DISPLAY = (
    "gross_return",
    "cumulative_pnl",
    "annual_return",
    "annual_volatility",
    "return_to_volatility",
    "sharpe",
    "max_drawdown",
    "turnover",
)
PORTFOLIO_TITLES = ("Gross", "Net P&L", "AR", "Volatility", "AR/Vol", "Sharpe", "MDD", "Turnover")
GROSS_DISPLAY = (
    "cumulative_pnl",
    "annual_return",
    "geometric_return",
    "annual_volatility",
    "return_to_volatility",
    "sharpe",
    "max_drawdown",
)
GROSS_TITLES = ("P&L", "AR", "Geometric AR", "Volatility", "AR/Vol", "Sharpe", "MDD")
LOWER = {"max_drawdown", "turnover", "annual_volatility"}
PERCENT = LOWER | {"geometric_return", "annual_return", "gross_return", "cumulative_pnl"}


def ranks(frame, columns=COLUMNS):
    """Rank raw means within one table. Ties share their best place and skip the next."""
    return pd.DataFrame(
        {
            key: frame[key].rank(method="min", ascending=key in LOWER, na_option="keep")
            for key in columns
        }
    )


def _format(key, value):
    if pd.isna(value):
        return "—"
    if key in PERCENT:
        return f"{100 * value:.2f}%"
    return format(value, ".3f" if key in PORTFOLIO else ".4f")


def result_table(
    frame,
    settings,
    path,
    *,
    strategy="equal",
    ablation=False,
    seed_scores=None,
    gross=False,
    selection=None,
):
    """Rank main comparisons only. Group ablations in a fixed component order."""
    columns, headings = COLUMNS, HEADINGS
    section, split = "FORECAST QUALITY", 4
    if seed_scores is not None:
        frame = frame.join(seed_scores)
        columns = (*FORECAST, *seed_scores.columns)
        headings = (*HEADINGS[: len(FORECAST)], *(str(seed) for seed in seed_scores.columns))
    elif gross:
        columns, headings = GROSS_DISPLAY, GROSS_TITLES
        section, split = "GROSS RETURNS", 3
    elif strategy != "historical_spread":
        columns, headings = PORTFOLIO_DISPLAY, PORTFOLIO_TITLES
        section, split = "RETURNS", 3
    if ablation:
        frame = frame.loc[[k for k in ABLATION_ORDER if k in frame.index]]
    places = None if ablation else ranks(frame, columns)
    has_sd = columns[0] + "_std" in frame
    height = 0.49 if has_sd else 0.34
    n = len(frame)
    bottom = 1.43 + n * height
    subject = "Component ablations" if ablation else "Model comparison"
    sample = (
        f"{len(settings['seeds'])} seeds" if "seeds" in settings else f"Seed {settings['seed']}"
    )
    start, end = settings["test_period"]
    period = f"{pd.Timestamp(start):%b %Y} – {pd.Timestamp(end):%b %Y}"
    subtitle = f"{period}     ·     {sample}     ·     {settings['rows']:,} scores per run"
    badge = "Forecasts"
    group = "RANK IC BY SEED"
    footnote = "Ranks use unrounded means on the left and individual seed values on the right."
    if strategy == "historical_spread":
        if settings.get("archive"):
            sample = "Original predictions"
        badge = "Historical median spreads"
        group = "MEDIAN SPREAD STATISTICS"
        subtitle = f"{period}     ·     {sample}     ·     241 signal days     ·     Fixed deduction of 10 bp per daily average"
        footnote = "Overlapping labels. AR/Vol is the original unscaled ratio. Turnover measures changes in group membership. No trading account is simulated."
    elif gross:
        subtitle = f"{period}     ·     {sample}     ·     {settings['portfolio_intervals']:,} intervals     ·     Before transaction costs"
        badge = STRATEGIES[strategy] + "   ·   50% long / 50% short"
        group = "GROSS RISK STATISTICS"
        footnote = "P&L is cumulative. AR annualizes the daily mean. Geometric AR annualizes compounded wealth. All figures exclude trading costs."
    elif seed_scores is None:
        subtitle = f"{period}     ·     {sample}     ·     {settings['portfolio_intervals']:,} intervals     ·     {fee_label(settings)}"
        badge = STRATEGIES[strategy] + "   ·   50% long / 50% short"
        group = "RISK AND TURNOVER"
        footnote = "Gross and net are cumulative. Risk and AR use net daily returns. Turnover is per rebalance."

    if strategy == "optimized" and seed_scores is None:
        kappa = settings.get("optimization", {}).get("l1_penalty", 0)
        if kappa:
            badge = f"CVXPY   ·   L1 penalty {kappa:g}   ·   50% long / 50% short"
        if selection:
            subtitle += f"     ·     {selection}"
    if ablation and seed_scores is not None:
        footnote = "The full model and each ablation use the same seeds. CSD, TAG and SP are removed one at a time."

    def draw(t):
        fig = figure(13.5, bottom + 0.74, t)
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 13.5), ylim=(bottom + 0.74, 0))
        ax.set_axis_off()

        def label(x, y, s, *, color=None, size=11, bold=False, align="center", serif=False):
            ax.text(
                x,
                y,
                s,
                ha=align,
                va="center",
                color=color or t.ink,
                fontsize=size,
                family=SERIF if serif else "DejaVu Sans",
                weight="bold" if bold else "normal",
            )

        label(
            0.22,
            0.30,
            f"{market_name(settings['market'])}   /   {subject}",
            size=16,
            bold=True,
            align="left",
            serif=True,
        )
        label(
            13.28,
            0.30,
            badge,
            color=t.accent,
            size=12,
            bold=True,
            align="right",
        )
        label(
            0.23,
            0.63,
            subtitle,
            color=t.muted,
            size=10,
            align="left",
        )
        ax.hlines([0.82, bottom], 0.2, 13.3, color=t.ink, lw=1.05)
        left, step = 2.05, 11.25 / len(columns)
        for name, a, b, color in (
            (section, 0, split, t.blue),
            (group, split, len(columns), t.accent),
        ):
            label(left + (a + b) * step / 2, 0.977, name, color=color, size=9, bold=True)
            ax.hlines(1.105, left + a * step + 0.04, left + b * step - 0.04, color=color, lw=0.75)
        label(0.25, 1.27, "Variant" if ablation else "Model", align="left", size=10.5, bold=True)
        for j, (name, key) in enumerate(zip(headings, columns)):
            label(
                left + (j + 0.5) * step,
                1.27,
                name if ablation else name + (" ↓" if key in LOWER else " ↑"),
                size=10,
                bold=True,
            )
        ax.hlines(1.43, 0.2, 13.3, color=t.rule, lw=0.85)
        accents = {1: t.accent, 2: t.blue, 3: t.amber}
        for i, (model, row) in enumerate(frame.iterrows()):
            top = 1.43 + i * height
            y = top + height / 2
            if i % 2:
                ax.fill_between([0.2, 13.3], top, top + height, color=t.band, lw=0)
            label(
                0.25,
                y,
                LABELS.get(model, model),
                bold=model == "transalpha",
                size=10.8,
                align="left",
            )
            for j, key in enumerate(columns):
                x = left + (j + 0.5) * step
                rank = None if ablation else places.at[model, key]
                color = accents.get(rank, t.ink)
                if rank in accents:
                    ax.fill_between(
                        [x - 0.59, x + 0.59],
                        top + 0.018,
                        top + height - 0.018,
                        color=color,
                        alpha=0.10,
                        lw=0,
                    )
                show_sd = (
                    has_sd
                    and isinstance(key, str)
                    and key + "_std" in frame
                    and not pd.isna(row[key])
                )
                mean_y = y - (0.084 if show_sd else 0)
                label(x, mean_y, _format(key, row[key]), bold=rank == 1, color=color, size=11)
                if rank in (2, 3):
                    label(
                        x + 0.49,
                        mean_y - 0.032,
                        "⋆" if rank == 2 else "†",
                        size=10,
                        color=color,
                        bold=True,
                    )
                if show_sd:
                    label(
                        x,
                        y + 0.105,
                        "(" + _format(key, row[key + "_std"]) + ")",
                        size=8.8,
                        color=t.muted,
                    )
        ax.vlines(left + split * step, 1.15, bottom, color=t.rule, lw=0.65)
        note = "Mean (sample SD) across seeds" if has_sd else "Single run"
        label(0.24, bottom + 0.235, note, align="left", color=t.muted, size=9.6)
        for x, s, c in (
            ()
            if ablation
            else (
                (5.1, "1st   Bold", t.accent),
                (6.6, "2nd   ⋆", t.blue),
                (7.95, "3rd   †", t.amber),
            )
        ):
            label(x, bottom + 0.235, s, color=c, size=10, bold=True)
        label(
            13.27,
            bottom + 0.235,
            "Matched by seed"
            if ablation and has_sd
            else ""
            if ablation
            else "↑ Higher is better"
            if seed_scores is not None
            else "↑ Higher is better    ↓ Lower is better",
            size=9.6,
            color=t.muted,
            align="right",
        )
        label(
            0.24,
            bottom + 0.52,
            footnote,
            size=9.5,
            align="left",
            color=t.muted,
        )
        return fig

    render(path, draw)
