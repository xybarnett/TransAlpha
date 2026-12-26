"""Compare TransAlpha with one component removed at a time."""

from dataclasses import replace

from .backtest import backtest, validate_options
from .config import reserve
from .evaluate import evaluate
from .models import VARIANTS
from .report import results
from .train import fit, training_data


def ablations(run, cfg, data, *, lr=None, decay=None):
    """Use the same panels, optimizer settings, seed and validation rule across fits."""
    runs = [replace(run, model=name) for name in VARIANTS]
    portfolio = cfg["backtest"]["horizon_bars"] is not None
    if portfolio:
        validate_options(cfg["backtest"], cfg["dataset"])
    dest = run.tables / "ablations.csv"
    reserve(dest)
    for item in runs:
        reserve(item.checkpoint, item.predictions, item.metrics / "evaluation.json")
        if portfolio:
            reserve(item.metrics / "backtest.json")

    # All four fits use only training and validation. Open test after selection.
    with training_data(run.inputs(data), cfg) as panels:
        for item in runs:
            fit(item, cfg, panels, lr=lr, decay=decay)
    for item in runs:
        evaluate(item, cfg, data)
        if portfolio:
            backtest(item, cfg, data)

    table, _ = results(runs, portfolio=portfolio)
    table["delta_ic"] = table.ic - table.ic.iloc[0]
    table["delta_rank_ic"] = table.rank_ic - table.rank_ic.iloc[0]
    table.to_csv(dest)
    print(table.round(5).to_string())
    print(f"Saved {dest}")
