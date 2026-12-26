"""Combine forecast and portfolio summaries from comparable runs."""

import json
from dataclasses import replace

import pandas as pd

from .config import reserve

FORECAST = ("ic", "rank_ic", "icir", "rank_icir")
PORTFOLIO = ("annual_return", "ir", "sharpe", "max_drawdown", "turnover")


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
            if strategy == "optimized":
                signature["optimization"] = simulation["optimization"]
            if simulation.get("epoch", evaluation["epoch"]) != evaluation["epoch"]:
                raise ValueError(f"Different checkpoint epochs for {run.model}")
            for key in ("horizon_bars", "cost_bps", "annual_days", "risk_free"):
                signature[key] = simulation[key]
            signature["cost_mode"] = simulation.get("cost_mode", "traded")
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
    from .style import output_paths
    from .tables import result_table

    frame, settings = results([replace(run, model=name) for name in names], strategy=strategy)
    stem = "results" if strategy == "equal" else "results_optimized"
    csv = run.tables / f"{stem}.csv"
    image = run.plots / f"{stem}.png"
    reserve(csv, *output_paths(image))
    result_table(frame, settings, image, strategy=strategy)
    frame.to_csv(csv)
    print(frame.round(5).to_string())
    print(f"Saved {csv} and {image}")
