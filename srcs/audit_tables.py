"""Cross-check the published table cells using per-run records and scalar statistics."""

import math
import statistics
from dataclasses import replace

import pandas as pd

from .models import VARIANTS
from .report import FORECAST, PORTFOLIO, read_record
from .style import ABLATION_ORDER
from .tables import PORTFOLIO_DISPLAY, ranks


def _compare(value, expected, location):
    if pd.isna(expected) and pd.isna(value):
        return 0.0
    if (
        pd.isna(expected)
        or pd.isna(value)
        or not math.isclose(value, expected, rel_tol=1e-11, abs_tol=1e-12)
    ):
        raise ValueError(f"{location} differs from run records. Got {value}, expected {expected}")
    return abs(value - expected)


def _daily_statistics(returns, days, hurdle):
    """Independently check the risk tables using scalar daily returns."""
    wealth = peak = 1.0
    drawdown = 0.0
    for r in returns:
        wealth *= 1 + r
        peak = max(peak, wealth)
        drawdown = max(drawdown, (peak - wealth) / peak)
    annual = statistics.fmean(returns) * days
    vol = statistics.stdev(returns) * math.sqrt(days) if len(returns) > 1 else None
    return dict(
        cumulative_pnl=wealth - 1,
        annual_return=annual,
        annual_volatility=vol,
        geometric_return=wealth ** (days / len(returns)) - 1,
        return_to_volatility=annual / vol if vol else None,
        sharpe=(annual - hurdle) / vol if vol else None,
        max_drawdown=drawdown,
        ir=None,
    )


def _verify_risk(run, tables, models, seeds, records):
    """Match both cost bases to interval ledgers before checking five-seed aggregates."""
    keys = ["model", "strategy", "seed"]
    daily = pd.read_csv(tables / "daily_pnl.csv.gz", dtype={"date": str})
    paths = daily.groupby(keys, sort=False)
    by_seed = pd.read_csv(tables / "risk_by_seed.csv").set_index([*keys, "basis"])
    averages = pd.read_csv(tables / "risk.csv").set_index(["model", "strategy", "basis"])
    n = 2 * len(models) * len(seeds)
    if (
        paths.ngroups != n
        or not by_seed.index.is_unique
        or len(by_seed) != n * 2
        or not averages.index.is_unique
        or len(averages) != len(models) * 4
    ):
        raise ValueError("Incomplete gross or net return coverage")
    errors = []
    for model in models:
        for strategy, stem in (("equal", "portfolio"), ("optimized", "optimized")):
            stats = {"gross": [], "net": []}
            for seed in seeds:
                item = replace(run, model=model, seed=seed)
                options = read_record(
                    item, "backtest.json" if strategy == "equal" else "optimized.json"
                )
                path = paths.get_group((model, strategy, seed)).set_index("date")
                ledger = pd.read_csv(item.metrics / f"{stem}.csv.gz", index_col="time")
                # Include the initial unit of capital and retain each trading gap.
                interval = ledger[["gross", "net"]]
                actual = (1 + interval).groupby(ledger.index.str[:8]).prod() - 1
                if not actual.index.equals(path.index) or len(path) != options["days"]:
                    raise ValueError(f"Trading dates differ for {item.key}")
                pd.testing.assert_frame_equal(
                    actual,
                    path[["gross_return", "daily_return"]].set_axis(actual.columns, axis=1),
                    check_names=False,
                    rtol=1e-11,
                    atol=1e-12,
                )
                pd.testing.assert_series_equal(
                    (1 + actual.net).cumprod() - 1,
                    path.cumulative_pnl,
                    check_names=False,
                    rtol=1e-11,
                    atol=1e-12,
                )
                for basis in stats:
                    key = (model, strategy, seed, basis)
                    values = _daily_statistics(
                        actual[basis].tolist(), options["annual_days"], options["risk_free"]
                    )
                    stats[basis].append(values)
                    source = records[model, seed, strategy]
                    _compare(
                        values["cumulative_pnl"],
                        source["gross_return" if basis == "gross" else "cumulative_pnl"],
                        key,
                    )
                    for k, value in values.items():
                        errors.append(_compare(by_seed.at[key, k], value, f"{key} {k}"))
            for basis, summaries in stats.items():
                key = (model, strategy, basis)
                for k in summaries[0]:
                    values = [row[k] for row in summaries]
                    for suffix, func in [("", statistics.fmean), ("_std", statistics.stdev)]:
                        expected = None if None in values else func(values)
                        errors.append(
                            _compare(averages.at[key, k + suffix], expected, f"{key} {k + suffix}")
                        )
    return dict(
        market=run.market,
        table="risk",
        models=len(models),
        seeds=len(seeds),
        checked_cells=len(errors),
        max_error=max(errors),
    )


def verify_tables(run, models, seeds, tables, forecast_only=False):
    """Check each seed, mean, sample SD, paired delta and rank in the comparison tables."""
    index = ["model", "seed"] if forecast_only else ["model", "seed", "strategy"]
    source = pd.read_csv(tables / "per_seed.csv").set_index(index)
    strategies = (None,) if forecast_only else ("equal", "optimized")
    if not source.index.is_unique or len(source) != len(models) * len(seeds) * len(strategies):
        raise ValueError("Missing or duplicated seed records")
    records = {}
    for model in models:
        for seed in seeds:
            item = replace(run, model=model, seed=seed)
            ev = read_record(item, "evaluation.json")
            forecast = {k: ev[k] for k in ("epoch", *FORECAST)}
            records[model, seed, None] = forecast
            for strategy in strategies:
                key = (model, seed)
                values = forecast.copy()
                if strategy:
                    key = (*key, strategy)
                    sim = read_record(
                        item, "optimized.json" if strategy == "optimized" else "backtest.json"
                    )
                    if sim["epoch"] != ev["epoch"]:
                        raise ValueError(f"Epoch mismatch for {key}")
                    values.update({k: sim[k] for k in PORTFOLIO})
                    records[key] = values
                for metric, value in values.items():
                    _compare(source.at[key, metric], value, f"{key} {metric}")

    main = [m for m in models if m not in VARIANTS[1:]] or models
    variants = [m for m in ABLATION_ORDER if m in models]
    panels = (
        [("results", None)]
        if forecast_only
        else [("forecasts", None), ("results", "equal"), ("results_optimized", "optimized")]
    )
    checks = []
    for stem, strategy in panels:
        for ablation, names in [(False, main), (True, variants)]:
            if ablation and ("transalpha" not in variants or len(variants) < 2):
                continue
            title = stem
            if ablation:
                title = (
                    "forecast_ablations"
                    if stem == "forecasts"
                    else stem.replace("results", "ablations")
                )
            columns = PORTFOLIO if strategy else FORECAST
            frame = pd.read_csv(tables / (title + ".csv"), index_col="model")
            if list(frame.index) != names:
                raise ValueError(f"Missing or reordered models in {title}")
            errors = []
            for model in names:
                rows = [records[model, seed, strategy] for seed in seeds]
                series = {k: [row[k] for row in rows] for k in columns}
                if ablation:
                    paired = (
                        ("annual_return", "sharpe", "max_drawdown", "turnover")
                        if strategy
                        else ("ic", "rank_ic")
                    )
                    for k in paired:
                        base = [records["transalpha", seed, strategy][k] for seed in seeds]
                        series["delta_" + k] = [
                            a - b if a is not None and b is not None else None
                            for a, b in zip(series[k], base)
                        ]
                for k, values in series.items():
                    for suffix, func in [("", statistics.fmean), ("_std", statistics.stdev)]:
                        expected = func(values) if None not in values else None
                        cell = k + suffix
                        errors.append(
                            _compare(frame.at[model, cell], expected, f"{title} {model} {cell}")
                        )
            displayed = () if ablation else PORTFOLIO_DISPLAY if strategy else FORECAST
            places = None if ablation else ranks(frame, displayed)
            for k in displayed:
                for model, x in frame[k].items():
                    if not pd.isna(x):
                        better = sum(
                            (
                                y < x
                                if k in ("max_drawdown", "turnover", "annual_volatility")
                                else y > x
                            )
                            for y in frame[k]
                        )
                        _compare(places.at[model, k], 1 + better, f"{title} {model} {k} rank")
            checks.append(
                dict(
                    market=run.market,
                    table=title,
                    models=len(names),
                    seeds=len(seeds),
                    checked_cells=len(errors),
                    max_error=max(errors),
                )
            )
    if not forecast_only:
        checks.append(_verify_risk(run, tables, models, seeds, records))
    return pd.DataFrame(checks)
