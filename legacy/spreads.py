"""Apply only the archived median-spread calculation to existing multi-seed scores.

These descriptive statistics use overlapping forward labels. They do not
represent either a holdings portfolio or an investable stream of returns.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from transalpha.config import DEFAULTS, Run, data_root, reserve
from transalpha.data import Panel, split_file
from transalpha.models import MODELS, VARIANTS
from transalpha.report import FORECAST, read_record
from transalpha.style import ABLATION_ORDER
from transalpha.tables import COLUMNS, result_table

# Fixed conventions from the 2024 historical reporting script.
BARS = 16
ANNUAL_DAYS = 242
COST = 0.001
HURDLE = 0.02


def measure(scores, labels, times):
    """One row per signal, columns aligned by ticker. Absences are NaN."""
    clock = np.array([t[:8] for t in times])
    days, counts = np.unique(clock, return_counts=True)
    if len(days) != 241 or not (counts == BARS).all() or not np.all(times[1:] > times[:-1]):
        raise ValueError("Expected the original 241 full signal days")
    available = np.isfinite(scores)
    if not np.array_equal(available, np.isfinite(labels)) or (available.sum(1) < 50).any():
        raise ValueError("Invalid historical cross section")
    # Block-wise medians bound temporary storage on full-market files.
    position = np.zeros(scores.shape, dtype=np.int8)
    legs = np.zeros((len(scores), 2))
    for start in range(0, len(scores), 128):
        ix = slice(start, start + 128)
        x = scores[ix]
        middle = np.nanmedian(x, axis=1, keepdims=True)
        for j, side in enumerate([x > middle, x < middle]):
            position[ix][side] = 1 if j == 0 else -1
            used = side.any(axis=1)
            legs[ix, j][used] = np.nanmedian(np.where(side[used], labels[ix][used], np.nan), axis=1)
    spreads = legs[:, 0] - legs[:, 1] - COST
    daily = spreads.reshape(-1, BARS).mean(axis=1)
    ar = daily.mean() * ANNUAL_DAYS
    vol = daily.std(ddof=1) * np.sqrt(ANNUAL_DAYS)
    # Historical convention starts the running peak at the first day's value.
    levels = (1 + daily).cumprod()
    mdd = np.max(1 - levels / np.maximum.accumulate(levels))
    prior = position[:-1]
    keep = (prior > 0).any(1) & (prior < 0).any(1)
    switches = np.abs(position[1:] - prior).sum(axis=1)
    denominator = 2 * available[1:][keep].sum()
    stats = dict(
        annual_return=ar,
        annual_volatility=vol,
        return_to_volatility=ar / vol if vol > 1.0e-10 else 0.0,
        sharpe=(ar - HURDLE) / vol if vol > 1.0e-10 else 0.0,
        max_drawdown=mdd,
        turnover=switches[keep].sum() / denominator if denominator else 0.0,
    )
    return stats, pd.Series(daily, index=days)


def run(args):
    reserve(args.out)
    args.out.mkdir()
    records = []
    paths = {}
    folder = args.data / "processed" / args.market
    with Panel(split_file(folder, "test"), dataset=DEFAULTS["dataset"]) as panel:
        # Current inference also scores the last slot of the initial history day.
        # The archived backtest starts the following morning.
        times = panel.labels
        if len(times) != 3857 or not np.array_equal(times[1:], panel.times[BARS:]):
            raise ValueError("Requires the aligned 2024 study")
        valid = panel.valid[panel.ends]
        ix = panel.grid[panel.ends, :, -1]
        labels = np.where(valid, panel.returns[ix], np.nan)
        ids = np.nonzero(valid)[1]
        offset = np.r_[0, valid.sum(1).cumsum()]
        scores = np.full(valid.shape, np.nan, dtype=np.float32)
        for name in args.models:
            for seed in args.seeds:
                item = Run(args.study, args.market, name, seed)
                ev = read_record(item, "evaluation.json")
                with h5py.File(item.predictions) as f:
                    if (
                        any(f.attrs[k] != v for k, v in item.identity.items())
                        or f.attrs["epoch"] != ev["epoch"]
                        or not np.array_equal(f["ticker"].asstr()[:], panel.symbols)
                        or not np.array_equal(f["time"].asstr()[:], times)
                        or not np.array_equal(f["offset"][:], offset)
                        or not np.array_equal(f["symbol"][:], ids)
                    ):
                        raise ValueError(f"Misaligned scores at {item.key}")
                    scores[valid] = f["prediction"][:]
                stats, paths[name, seed] = measure(scores[1:], labels[1:], times[1:])
                records.append(dict(**item.identity, **{k: ev[k] for k in FORECAST}, **stats))
            print(name, flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(args.out / "per_seed.csv", index=False)
    pd.DataFrame(paths).rename_axis("signal_date").to_csv(args.out / "daily_spreads.csv.gz")
    grouped = frame.groupby("model", sort=False)[[*COLUMNS, "annual_volatility"]]
    table = grouped.mean().join(grouped.std(ddof=1).add_suffix("_std"))
    info = dict(
        market=args.market,
        seeds=args.seeds,
        test_period=(times[1][:8], times[-1][:8]),
        rows=len(ids),
    )
    for stem, names in [
        ("main", [n for n in args.models if n not in VARIANTS[1:]]),
        ("ablations", [n for n in ABLATION_ORDER if n in args.models]),
    ]:
        if not names or (stem == "ablations" and len(names) < 2):
            continue
        subset = table.loc[names]
        subset.to_csv(args.out / (stem + ".csv"))
        result_table(
            subset,
            info,
            args.out / (stem + ".png"),
            ablation=stem == "ablations",
            strategy="historical_spread",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--market", choices=("csi300", "csi500"), required=True)
    p.add_argument("--data", type=Path, default=data_root())
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=MODELS, default=DEFAULTS["study"]["models"])
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULTS["study"]["seeds"])
    args = p.parse_args()
    if (
        len(set(args.seeds)) != len(args.seeds)
        or len(args.seeds) < 2
        or len(set(args.models)) != len(args.models)
    ):
        p.error("Use distinct model names and at least two distinct seeds")
    run(args)
