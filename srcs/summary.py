"""Aggregate independently trained seeds, preserving paired comparisons."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .config import reserve, write_json
from .models import VARIANTS
from .plot import comparison, draw_correlations
from .pnl import draw_pnl
from .report import FORECAST, PORTFOLIO, read_record, results
from .style import STRATEGIES
from .tables import result_table


def _path(run, strategy, times):
    name = "portfolio" if strategy == "equal" else "optimized"
    ledger = pd.read_csv(run.metrics / f"{name}.csv.gz", usecols=["time", "net"])
    if not np.array_equal(ledger.time, times) or not np.isfinite(ledger.net).all():
        raise ValueError(f"Invalid {strategy} ledger for {run.key}")
    daily = (1 + ledger.net).groupby(ledger.time.str[:8]).prod() - 1
    return pd.DataFrame(
        {
            "date": daily.index,
            "model": run.model,
            "seed": run.seed,
            "strategy": strategy,
            "daily_return": daily.values,
            "cumulative_pnl": (1 + daily.values).cumprod() - 1,
        }
    )


def _stats(frame, keys, columns):
    """Mean and sample SD. Leave a metric blank if even one seed is undefined."""
    grouped = frame.groupby(keys, sort=False)[list(columns)]
    complete = grouped.count().eq(grouped.size(), axis=0)
    mean = grouped.mean().where(complete)
    return mean.join(grouped.std(ddof=1).where(complete).add_suffix("_std"))


def _ablations(frame, columns):
    subset = frame[frame.model.isin(VARIANTS)].copy()
    full = subset[subset.model == "transalpha"].set_index("seed")
    for metric in ("ic", "rank_ic"):
        subset["delta_" + metric] = subset[metric] - subset.seed.map(full[metric])
    return _stats(subset, "model", [*columns, "delta_ic", "delta_rank_ic"])


def collect(run, models, seeds, *, forecast_only=False):
    """Check configuration and exact stock keys before combining means or P&L paths."""
    records, paths, matrices = [], [], []
    reference, params, training = None, None, None
    configurations = {}
    with h5py.File(replace(run, model=models[0], seed=seeds[0]).predictions) as first:
        times = first["time"].asstr()[:]
        for seed in seeds:
            items = [replace(run, model=model, seed=seed) for model in models]
            frame, info = results(items, portfolio=not forecast_only)
            info.pop("seed")
            if reference is not None and info != reference:
                raise ValueError("Coverage or backtest settings differ between seeds")
            reference = info
            matrices.append(comparison(items, first))
            for item in items:
                config = read_record(item, "config.json")
                protocol = (config["training"], config["selection"])
                if training is not None and protocol != training:
                    raise ValueError(f"Training or selection rule differs at {item.key}")
                training = protocol
                model_config = {
                    k: config.get(k)
                    for k in ("architecture", "optimizer", "loss", "validation_end")
                }
                if configurations.setdefault(item.model, model_config) != model_config:
                    raise ValueError(f"Model settings differ between seeds for {item.model}")
                epoch = int(frame.at[item.model, "epoch"])
                forecast = {
                    "model": item.model,
                    "seed": seed,
                    "epoch": epoch,
                    **{k: frame.at[item.model, k] for k in FORECAST},
                }
                if forecast_only:
                    records.append(forecast)
                    continue
                optimized = read_record(item, "optimized.json")
                if optimized["epoch"] != epoch or any(
                    optimized[k] != info[k]
                    for k in (
                        "horizon_bars",
                        "annual_days",
                        "cost_bps",
                        "cost_mode",
                        "risk_free",
                        "intervals",
                        "days",
                    )
                ):
                    raise ValueError(f"Portfolio settings or epochs differ at {item.key}")
                if params is not None and optimized["optimization"] != params:
                    raise ValueError(f"Optimization settings differ at {item.key}")
                params = optimized["optimization"]
                for strategy, row in (("equal", frame.loc[item.model]), ("optimized", optimized)):
                    path = _path(item, strategy, times)
                    paths.append(path)
                    records.append(
                        {
                            **forecast,
                            "strategy": strategy,
                            **{k: row[k] for k in PORTFOLIO},
                            "cumulative_pnl": path.cumulative_pnl.iloc[-1],
                        }
                    )
    reference.update(
        seeds=seeds,
        models=models,
        training=training[0],
        selection=training[1],
        forecast_only=forecast_only,
    )
    if not forecast_only:
        reference["optimization"] = params
    return (
        pd.DataFrame(records),
        pd.concat(paths, ignore_index=True) if paths else None,
        np.mean(matrices, axis=0),
        reference,
    )


def summary_paths(run, seeds, forecast_only):
    suffix = "-forecasts" if forecast_only else ""
    tag = Path(run.market) / ("seeds-" + "-".join(map(str, seeds)) + suffix)
    return run.root / "metrics" / tag, run.root / "plots" / tag


def summary(run, models, seeds, *, forecast_only=False):
    tables, plots = summary_paths(run, seeds, forecast_only)
    reserve(tables, plots)
    rows, daily, matrix, info = collect(run, models, seeds, forecast_only=forecast_only)
    main = [m for m in models if m not in VARIANTS[1:]] or models
    indices = [models.index(name) for name in main]
    matrix = matrix[np.ix_(indices, indices)]
    tables.mkdir()
    plots.mkdir()
    write_json(tables / "settings.json", info)
    rows.to_csv(tables / "per_seed.csv", index=False)
    if not forecast_only:
        portfolios = _stats(rows, ["model", "strategy"], (*PORTFOLIO, "cumulative_pnl"))
        portfolios.to_csv(tables / "portfolios.csv")
        daily.to_csv(tables / "daily_pnl.csv.gz", index=False)
        draw_pnl(daily, main, info, plots)
    columns = FORECAST if forecast_only else (*FORECAST, *PORTFOLIO)
    seed_scores = (
        rows.pivot(index="model", columns="seed", values="rank_ic")[seeds]
        if forecast_only
        else None
    )
    for strategy in (None,) if forecast_only else STRATEGIES:
        subset = rows if forecast_only else rows[rows.strategy == strategy]
        table = _stats(subset, "model", columns).loc[main]
        stem = "results_optimized" if strategy == "optimized" else "results"
        table.to_csv(tables / f"{stem}.csv")
        result_table(table, info, plots / f"{stem}.png", strategy=strategy, seed_scores=seed_scores)
        if "transalpha" in models and set(VARIANTS[1:]).intersection(models):
            ablations = _ablations(subset, columns)
            name = "ablations_optimized" if strategy == "optimized" else "ablations"
            ablations.to_csv(tables / f"{name}.csv")
            result_table(
                ablations,
                info,
                plots / f"{name}.png",
                strategy=strategy,
                ablation=True,
                seed_scores=seed_scores,
            )
    if len(main) > 1:
        pd.DataFrame(matrix, index=main, columns=main).to_csv(tables / "correlations.csv")
        draw_correlations(matrix, main, run.market, plots / "heatmap.pdf", plots / "dendrogram.pdf")
    print(table[list(FORECAST)].round(5).to_string())
    print(f"Saved {tables} and {plots}")
