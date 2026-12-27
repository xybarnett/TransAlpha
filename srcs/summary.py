"""Aggregate independently trained seeds, preserving paired comparisons."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .audit_tables import verify_tables
from .backtest import path_statistics, summarize
from .config import reserve, write_json
from .models import VARIANTS
from .plot import comparison, draw_correlations
from .pnl import draw_pnl
from .report import FORECAST, PORTFOLIO, PROTOCOL_FIELDS, read_record, results
from .style import ABLATION_ORDER, STRATEGIES
from .tables import result_table


def _path(run, strategy, times, info, row):
    name = "portfolio" if strategy == "equal" else "optimized"
    cols = ["net", "gross"]
    ledger = pd.read_csv(run.metrics / f"{name}.csv.gz", index_col="time")
    if (
        len(ledger) != info["portfolio_intervals"]
        or not ledger.index.is_monotonic_increasing
        or not ledger.index.is_unique
        or ledger.index[0] != info["first_fill"]
        or ledger.index[-1] != info["last_mark"]
        or ledger.index[0] <= times[0]
        or not pd.Index(times[1:]).isin(ledger.index).all()
        or not np.isfinite(ledger[cols]).all().all()
    ):
        raise ValueError(f"Invalid {strategy} ledger for {run.key}")
    daily = (1 + ledger[cols]).groupby(ledger.index.str[:8]).prod() - 1
    net = (1 + daily.net).cumprod() - 1
    recomputed = summarize(ledger, info["annual_days"], info["risk_free"])

    def matches(k):
        value = recomputed[k]
        return pd.isna(row[k]) if value is None else np.isclose(value, row[k], rtol=0, atol=1e-9)

    if (
        len(daily) != info["portfolio_days"]
        or not all(matches(k) for k in PORTFOLIO)
        or not np.allclose((1 + ledger.net).cumprod(), ledger.nav, rtol=0, atol=1e-10)
    ):
        raise ValueError(f"Portfolio statistics differ from the ledger for {run.key}")
    return pd.DataFrame(
        dict(
            date=daily.index,
            model=run.model,
            seed=run.seed,
            strategy=strategy,
            daily_return=daily.net.values,
            gross_return=daily.gross.values,
            cumulative_pnl=net.values,
        )
    )


def _stats(frame, keys, columns):
    """Mean and sample SD. Leave a metric blank if even one seed is undefined."""
    grouped = frame.groupby(keys, sort=False)[list(columns)]
    complete = grouped.count().eq(grouped.size(), axis=0)
    mean = grouped.mean().where(complete)
    return mean.join(grouped.std(ddof=1).where(complete).add_suffix("_std"))


def risk_report(daily, info, tables, plots, main):
    """Separate the effect of fees from each model's underlying strategy."""
    records = []
    for (model, strategy, seed), group in daily.groupby(["model", "strategy", "seed"], sort=False):
        for basis, series in (("gross", group.gross_return), ("net", group.daily_return)):
            metrics = path_statistics(series, info["annual_days"], info["risk_free"])
            records.append(dict(model=model, strategy=strategy, seed=seed, basis=basis, **metrics))
    frame = pd.DataFrame(records).astype({"ir": float})
    frame.to_csv(tables / "risk_by_seed.csv", index=False)
    stats = _stats(frame, ["model", "strategy", "basis"], list(metrics))
    stats.to_csv(tables / "risk.csv")
    variants = [m for m in ABLATION_ORDER if m in info["models"]]
    for strategy in STRATEGIES:
        gross = stats.xs((strategy, "gross"), level=("strategy", "basis"))
        stem = f"gross_{strategy}"
        result_table(gross.loc[main], info, plots / f"{stem}.png", strategy=strategy, gross=True)
        if "transalpha" in variants and len(variants) > 1:
            result_table(
                gross.loc[variants],
                info,
                plots / f"{stem}_ablations.png",
                strategy=strategy,
                gross=True,
                ablation=True,
            )


def _ablations(frame, columns):
    subset = frame[frame.model.isin(VARIANTS)].copy()
    full = subset[subset.model == "transalpha"].set_index("seed")
    paired = (
        ("ic", "rank_ic")
        if "ic" in columns
        else ("annual_return", "sharpe", "max_drawdown", "turnover")
    )
    for metric in paired:
        subset["delta_" + metric] = subset[metric] - subset.seed.map(full[metric])
    table = _stats(subset, "model", [*columns, *("delta_" + k for k in paired)])
    return table.loc[[m for m in ABLATION_ORDER if m in table.index]]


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
                if (
                    optimized["epoch"] != epoch
                    or any(optimized[k] != info[k] for k in PROTOCOL_FIELDS)
                    or any(optimized[k] != info["portfolio_" + k] for k in ("days", "intervals"))
                ):
                    raise ValueError(f"Portfolio settings or epochs differ at {item.key}")
                if params is not None and optimized["optimization"] != params:
                    raise ValueError(f"Optimization settings differ at {item.key}")
                params = optimized["optimization"]
                for strategy, row in (("equal", frame.loc[item.model]), ("optimized", optimized)):
                    path = _path(item, strategy, times, info, row)
                    paths.append(path)
                    records.append(
                        {
                            **forecast,
                            "strategy": strategy,
                            **{k: row[k] for k in PORTFOLIO},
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
        reference["portfolio_ir"] = "Unavailable. No reference return series supplied."
    return (
        pd.DataFrame(records) if forecast_only else pd.DataFrame(records).astype({"ir": float}),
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
        portfolios = _stats(rows, ["model", "strategy"], PORTFOLIO)
        portfolios.to_csv(tables / "portfolios.csv")
        daily.to_csv(tables / "daily_pnl.csv.gz", index=False)
        risk_report(daily, info, tables, plots, main)
        draw_pnl(daily, main, info, plots)
    forecasts = rows.drop_duplicates(["model", "seed"])
    for strategy in (None,) if forecast_only else (None, *STRATEGIES):
        subset = forecasts if strategy is None else rows[rows.strategy == strategy]
        columns = FORECAST if strategy is None else PORTFOLIO
        seed_scores = (
            forecasts.pivot(index="model", columns="seed", values="rank_ic")[seeds]
            if strategy is None
            else None
        )
        table = _stats(subset, "model", columns).loc[main]
        stem = "results_optimized" if strategy == "optimized" else "results"
        if strategy is None and not forecast_only:
            stem = "forecasts"
        table.to_csv(tables / f"{stem}.csv")
        result_table(table, info, plots / f"{stem}.png", strategy=strategy, seed_scores=seed_scores)
        if "transalpha" in models and set(VARIANTS[1:]).intersection(models):
            ablations = _ablations(subset, columns)
            name = "ablations_optimized" if strategy == "optimized" else "ablations"
            if strategy is None and not forecast_only:
                name = "forecast_ablations"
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
    verify_tables(run, models, seeds, tables, forecast_only).to_csv(
        tables / "table_checks.csv", index=False
    )
    print(_stats(forecasts, "model", FORECAST).loc[main, list(FORECAST)].round(5).to_string())
    print(f"Saved {tables} and {plots}")
