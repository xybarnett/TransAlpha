"""Common colors, typography and output formats for print and GitHub."""

from dataclasses import dataclass

LABELS = {
    "transalpha": "TransAlpha",
    "transalpha_no_csd": "w/o CSD",
    "transalpha_no_temporal": "w/o TAG",
    "transalpha_no_pooling": "w/o SP",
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

ABLATION_ORDER = (
    "transalpha",
    "transalpha_no_temporal",
    "transalpha_no_csd",
    "transalpha_no_pooling",
)

STRATEGIES = {"equal": "Equal weight", "optimized": "CVXPY"}
SERIF = "DejaVu Serif"


@dataclass(frozen=True)
class Theme:
    paper: str
    ink: str
    muted: str
    rule: str
    accent: str
    blue: str
    amber: str
    band: str
    dark: bool = False


LIGHT = Theme(
    "#ffffff", "#14293e", "#485d70", "#c4d0db", "#006c62", "#295dba", "#9b4d0c", "#eff4f8"
)
DARK = Theme(
    "#0d1117", "#edf3fa", "#adbed0", "#354455", "#5ae0c2", "#8ebeff", "#ffc17a", "#161f2b", True
)


def market_name(market):
    return "CSI " + market[3:] if market.startswith("csi") else market.replace("_", " ").title()


def figure(width, height, theme, *, layout=None):
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ValueError("Install the plots extra with pip install '.[plots]'") from exc
    return Figure(figsize=(width, height), facecolor=theme.paper, layout=layout)


def output_paths(path):
    return (
        path.with_suffix(".png"),
        path.with_suffix(".pdf"),
        path.with_name(path.stem + "-dark.png"),
    )


def render(path, draw):
    """One geometry for both color schemes and a vector PDF for print."""
    from .config import reserve

    png, pdf, night = output_paths(path)
    reserve(png, pdf, night)
    for theme, dest in ((LIGHT, png), (DARK, night)):
        fig = draw(theme)
        fig.savefig(dest, dpi=150, facecolor=theme.paper)
        if not theme.dark:
            fig.savefig(pdf, facecolor=theme.paper)
        fig.clear()


def heading(fig, theme, title, note):
    fig.text(
        0.045, 0.942, title, family=SERIF, fontsize=17, weight="bold", color=theme.ink, va="center"
    )
    fig.text(0.046, 0.885, note, fontsize=10.5, color=theme.muted, va="center")


def axes_style(ax, theme):
    ax.set_facecolor(theme.paper)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=theme.muted, labelsize=10, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=theme.rule, lw=0.6)


def fee_label(settings):
    return f"{settings['cost_bps']:g} bp on closed notional"
