"""Combine forecast and portfolio summaries from comparable runs."""

import json
from dataclasses import replace

import pandas as pd

from .config import reserve

FORECAST = ("ic", "rank_ic", "icir", "rank_icir")
PROTOCOL_FIELDS = (
    "protocol",
    "price_grid",
    "annual_days",
    "risk_free",
    "cost_mode",
    "cost_bps",
    "first_fill",
    "last_mark",
)
PORTFOLIO = (
    "gross_return",
    "cumulative_pnl",
    "annual_return",
    "annual_volatility",
    "ir",
    "return_to_volatility",
    "sharpe",
    "max_drawdown",
    "turnover",
)


def read_record(run, filename):
    record = json.loads((run.metrics / filename).read_text(encoding="utf8"))
    if any(record[k] != v for k, v in run.identity.items()):
        raise ValueError(f"Experiment identity mismatch in {run.metrics / filename}")
    return record


def results(runs, *, portfolio=True, strategy="equal"):
    """Refuse comparisons across different test coverage or portfolio settings."""
    reference = None
    data = {}
    coverage = None
    for run in runs:
        if run.model in data:
            raise ValueError(f"Duplicate model {run.model}")
        evaluation = read_record(run, "evaluation.json")
        config = read_record(run, "config.json")
        signature = {
            key: evaluation[key] for key in ("market", "seed", "rows", "intervals", "days")
        }
        signature.update(dataset=config["dataset"], features=config["features"])
        keys = pd.read_csv(run.metrics / "intervals.csv.gz", usecols=["time", "stocks"])
        if coverage is not None and not coverage.equals(keys):
            raise ValueError(f"Test timestamps or stock counts differ for {run.model}")
        coverage = keys
        row = {k: evaluation[k] for k in ("epoch", *FORECAST)}
        if portfolio:
            name = "optimized.json" if strategy == "optimized" else "backtest.json"
            simulation = read_record(run, name)
            if simulation["protocol"] != "next-open-v2" or simulation["ir"] is not None:
                raise ValueError("Obsolete portfolio report. Recompute with observed prices.")
            if strategy == "optimized":
                signature["optimization"] = simulation["optimization"]
            if simulation["epoch"] != evaluation["epoch"]:
                raise ValueError(f"Different checkpoint epochs for {run.model}")
            for key in PROTOCOL_FIELDS:
                signature[key] = simulation[key]
            for key in ("intervals", "days"):
                signature["portfolio_" + key] = simulation[key]
            row.update({k: simulation[k] for k in PORTFOLIO})
        if reference is not None and reference != signature:
            raise ValueError(f"Inconsistent test coverage or backtest settings for {run.model}")
        reference = signature
        data[run.model] = row
    frame = pd.DataFrame.from_dict(data, orient="index", dtype=float)
    frame.index.name = "model"
    frame["epoch"] = frame.epoch.astype(int)
    reference["test_period"] = (coverage.time.iloc[0][:8], coverage.time.iloc[-1][:8])
    return frame, reference


def report(run, names, strategy="equal"):
    from .style import ABLATION_ORDER, output_paths
    from .tables import result_table

    frame, settings = results([replace(run, model=name) for name in names], strategy=strategy)
    stem = "results" if strategy == "equal" else "results_optimized"
    csv = run.tables / f"{stem}.csv"
    image = run.plots / f"{stem}.png"
    variants = [n for n in ABLATION_ORDER if n in frame.index]
    main = [n for n in names if n not in ABLATION_ORDER[1:]]
    has_variants = any(n in ABLATION_ORDER[1:] for n in names)
    separate = has_variants and any(n not in ABLATION_ORDER for n in names)
    variant_plot = image.with_name(stem + "_ablations.png")
    reserve(csv, *output_paths(image), *(output_paths(variant_plot) if separate else ()))
    if separate:
        result_table(frame.loc[main], settings, image, strategy=strategy)
        result_table(frame.loc[variants], settings, variant_plot, strategy=strategy, ablation=True)
    else:
        result_table(frame, settings, image, strategy=strategy, ablation=has_variants)
    frame.to_csv(csv)
    print(frame.round(5).to_string())
    print(f"Saved {csv} and {image}")
