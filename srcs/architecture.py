"""Render the TransAlpha forward pass with values from one real test cross section."""

import numpy as np
import torch

from .data import Panel, check_order, split_file
from .evaluate import load_checkpoint
from .models import build
from .style import SERIF, figure, market_name, render


@torch.inference_mode()
def forward_example(run, data):
    """Use the first eligible time and first eligible ticker. No test labels enter the trace."""
    saved = load_checkpoint(run.checkpoint)
    cfg = saved["config"]
    if run.model != "transalpha" or any(cfg[key] != val for key, val in run.identity.items()):
        raise ValueError("Expected a matching full TransAlpha checkpoint")
    net = build(run.model, cfg["features"], **cfg["architecture"])
    net.load_state_dict(saved["weights"])
    net.eval()
    with Panel(
        split_file(run.inputs(data), "test"), dataset=cfg["dataset"], include_returns=False
    ) as test:
        check_order(cfg["validation_end"], test, cfg["features"])
        x, _ = test.batch(0, "cpu")
        ticker = test.symbols[np.flatnonzero(test.valid[test.ends[0]])[0]]
        time = test.labels[0]
    z = net.input_proj(net.csd(x))
    weights = net.temporal_gate.time_scorer(z).softmax(dim=1)
    h = net.temporal_gate(z)
    pooled = torch.cat((h[:, -1], h.amax(dim=1)), dim=1)
    scores = net.output_head(pooled)
    torch.testing.assert_close(h, z * weights)
    torch.testing.assert_close(scores, net(x))
    return dict(
        x=x[:8, :, :10].numpy(),
        shape=x.shape,
        width=h.shape[2],
        weights=weights[0, :, 0].numpy(),
        gated=h[0].T.numpy(),
        ticker=ticker,
        time=time,
        score=scores[0, 0].item(),
        epoch=saved["epoch"],
        threshold=net.csd.noise_threshold.abs().item(),
    )


def _slices(ax, sample, theme):
    """Draw actual stock × factor slices at the start, midpoint and end of the window."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    x = sample["x"]
    n, length, d = x.shape
    cmap = LinearSegmentedColormap.from_list("factors", [theme.amber, theme.band, theme.blue])
    scale = max(np.abs(x).max(), np.finfo(float).eps)
    for j, index in enumerate((0, (length - 1) // 2, length - 1)):
        left, top = 71 + 91 * j, 186 + 23 * j
        ax.add_patch(
            Rectangle((left, top), 150, 108, facecolor=theme.paper, edgecolor=theme.rule, lw=0.9)
        )
        for r, c in np.ndindex(n, d):
            value = x[r, index, c]
            ax.add_patch(
                Rectangle(
                    (left + 2 + c * 146 / d, top + 2 + r * 104 / n),
                    146 / d - 1,
                    104 / n - 1,
                    color=cmap(0.5 + 0.5 * value / scale),
                    lw=0,
                )
            )
        ax.text(
            left + 146,
            top - 6,
            f"ℓ = {index + 1}",
            ha="right",
            va="bottom",
            color=theme.muted,
            fontsize=10,
        )


def _attention(ax, sample, theme):
    weights = sample["weights"]
    length = len(weights)
    left, top, w, h = 575, 183, 365, 149
    dx = w / length
    ymax = weights.max() * 1.09
    for i, a in enumerate(weights):
        x = left + (i + 0.5) * dx
        color = theme.accent if a >= 1 / length else theme.muted
        ax.vlines(x, top + h * (1 - a / ymax), top + h, color=color, lw=min(10, dx * 0.52))
    ax.hlines(top + h, left, left + w, color=theme.rule, lw=1)
    equal = top + h * (1 - 1 / length / ymax)
    ax.hlines(equal, left, left + w, color=theme.ink, lw=1, ls=(0, (3, 3)))
    ax.text(left - 8, equal, "1/L", ha="right", va="center", color=theme.muted, fontsize=10)
    ax.text(left - 8, top + h, "0", ha="right", va="center", color=theme.muted, fontsize=10)
    for i in np.unique(np.linspace(0, length - 1, 4, dtype=int)):
        ax.text(
            left + (i + 0.5) * dx,
            top + h + 16,
            str(i + 1),
            ha="center",
            va="center",
            fontsize=9,
            color=theme.muted,
        )


def _pool(ax, sample, theme):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    # First six active hidden channels for this stock. Retain all lags and use one color scale.
    gated = sample["gated"]
    rows = np.flatnonzero(gated.max(axis=1) > 0)[:6]
    if not len(rows):
        raise ValueError("No active hidden channels at the first eligible ticker")
    values = gated[rows]
    left, top, w, h = 1062, 187, 385, 145
    dx = w / values.shape[1]
    dy = h / len(values)
    cmap = LinearSegmentedColormap.from_list("activations", [theme.band, theme.blue])
    scale = values.max()
    for j, row in enumerate(values):
        y = top + j * dy
        ax.text(
            left - 11,
            y + dy / 2,
            str(rows[j] + 1),
            ha="right",
            va="center",
            fontsize=9,
            color=theme.muted,
        )
        for i, v in enumerate(row):
            x = left + i * dx
            ax.add_patch(Rectangle((x, y), dx - 1.2, dy - 1.2, color=cmap(v / scale), lw=0))
            if v == row.max():
                ax.scatter(
                    x + dx / 2,
                    y + dy / 2,
                    marker="D",
                    s=26,
                    color=theme.amber,
                    edgecolor=theme.paper,
                    lw=0.85,
                )
    ax.add_patch(
        Rectangle((left + w - dx - 1, top - 2), dx + 1, h + 3, ec=theme.accent, fc="none", lw=1.8)
    )
    for i in np.unique(np.linspace(0, values.shape[1] - 1, 4, dtype=int)):
        ax.text(
            left + (i + 0.5) * dx,
            top + h + 16,
            str(i + 1),
            ha="center",
            va="center",
            fontsize=9,
            color=theme.muted,
        )


def _draw(sample, run, theme):
    from matplotlib.patches import Rectangle

    t = theme
    fig = figure(15, 7.6, t)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1500), ylim=(760, 0))
    ax.set_axis_off()

    def text(x, y, s, size=12, *, color=None, bold=False, align="left", serif=False):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            ha=align,
            va="center",
            color=color or t.ink,
            fontweight="bold" if bold else "normal",
            family=SERIF if serif else "DejaVu Sans",
        )

    n, length, features = sample["shape"]
    width = sample["width"]
    text(30, 37, "TransAlpha", 21, bold=True, serif=True)
    text(253, 41, "Intraday stock return forecasting", 14, color=t.muted)
    text(
        1470,
        40,
        f"{market_name(run.market)}    /    N = {n} stocks     L = {length} bars     D = {features} factors     d = {width}",
        12,
        align="right",
    )
    ax.hlines(78, 28, 1472, color=t.rule, lw=0.9)
    for x, title, code, c in (
        (30, "Cross-sectional denoising", "A", t.blue),
        (525, "Temporal attention gating", "B", t.accent),
        (1020, "Smart Pooling", "C", t.amber),
    ):
        ax.hlines(78, x, x + 65, color=c, lw=3)
        text(x, 114, code, 14, bold=True, color=c)
        text(x + 36, 114, title, 14, bold=True, serif=True)
    for x, s in ((505, r"$\widetilde{X}$"), (1000, r"$H$")):
        ax.vlines(x, 107, 589, color=t.rule, lw=0.7, zorder=-1)
        ax.add_patch(Rectangle((x - 28, 214), 56, 68, fc=t.paper, ec="none"))
        text(x, 236, s, 14, color=t.ink, align="center")
        ax.annotate(
            "",
            (x + 25, 263),
            (x - 25, 263),
            arrowprops=dict(arrowstyle="-|>", color=t.ink, lw=1.4, mutation_scale=14),
        )
    _slices(ax, sample, t)
    _attention(ax, sample, t)
    _pool(ax, sample, t)
    text(256, 382, "Stock × factor slices of the input window", 11, color=t.muted, align="center")
    text(
        754,
        382,
        "Attention by bar     ·     dashed line is uniform",
        11,
        color=t.muted,
        align="center",
    )
    text(1030, 382, "◆  channel peak", 11, bold=True, color=t.amber)
    text(1447, 382, "□  final bar", 11, bold=True, color=t.accent, align="right")
    ax.hlines(412, 30, 1470, color=t.rule, lw=0.75)
    text(40, 447, r"$\beta = N^{-1}\sum_i X_i,\quad \alpha=X-\beta$", 14)
    text(40, 492, r"$M=\mathbf{1}\!\left[\,|\alpha| > \tau\,\right]$", 14)
    text(40, 537, r"$\widetilde{X}=\alpha\odot(1-M+M\odot s_\alpha)+\beta\odot s_\beta$", 13)
    text(
        40,
        577,
        r"$X,\ \widetilde{X}\ \in\ \mathbb{R}^{N\times L\times D}$",
        12,
        bold=True,
        color=t.blue,
    )
    text(536, 447, r"$Z=\mathrm{Project}(\widetilde{X})$", 14)
    text(536, 492, r"$a=\mathrm{softmax}_{L}(Zw+b)$", 14)
    text(536, 532, r"$H=Z\odot a,\quad \sum_{\ell=1}^{L} a_{i\ell}=1$", 14)
    text(
        536,
        577,
        r"$a\in\mathbb{R}^{N\times L\times 1},\quad H\in\mathbb{R}^{N\times L\times d}$",
        12,
        color=t.accent,
    )
    text(1031, 447, r"$u_i=H_{i,L,:}$", 14)
    text(1031, 492, r"$v_{ij}=\max_{\ell}\ H_{i,\ell,j}$", 14)
    text(1031, 537, r"$P_i=\mathrm{Concat}(u_i,v_i)$", 14)
    text(1031, 577, r"$P\in\mathbb{R}^{N\times 2d}$", 12, color=t.amber)
    ax.add_patch(Rectangle((28, 610), 1444, 66, fc=t.band, ec="none"))
    text(46, 643, "Output head", 13, bold=True, serif=True)
    text(
        232,
        643,
        r"$P$    →    Linear $(2d \rightarrow d/2)$    →    LayerNorm    →    ReLU    →    Dropout    →    Linear $(d/2 \rightarrow 1)$",
        12,
    )
    text(
        1448,
        643,
        r"$\widehat{Y}_{t+1}\in\mathbb{R}^{N\times 1}$",
        15,
        color=t.accent,
        bold=True,
        align="right",
    )
    text(
        30,
        701,
        "Projection    /    Linear (D → d), LayerNorm, ReLU and dropout.    The stock mean is computed separately for each bar and factor.",
        10.8,
        color=t.muted,
    )
    time = sample["time"]
    date = f"{time[:4]}-{time[4:6]}-{time[6:8]}   {time[9:11]}:{time[11:13]}"
    text(
        30,
        734,
        f"Observed forward pass    /    {date}     ·     {sample['ticker']}     ·     seed {run.seed}, epoch {sample['epoch']}     ·     fitted τ = {sample['threshold']:.5f}     ·     score {sample['score']:+.5f}",
        10.8,
        color=t.muted,
    )
    return fig


def architecture(run, data):
    sample = forward_example(run, data)
    path = run.plots / "architecture.png"
    render(path, lambda theme: _draw(sample, run, theme))
    print(f"Saved {path} with a dark variant and print PDF")
