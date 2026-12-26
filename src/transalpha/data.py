"""Preprocessed HDF5 split and single-timestamp sampling."""

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

HISTORY = 16
SLOTS = tuple(
    f"{m // 60:02d}{m % 60:02d}00" for start in (585, 795) for m in range(start, start + 120, 15)
)


def data_root():
    return Path(os.environ.get("TRANSALPHA_DATA", "data")).expanduser()


def split_file(directory, split):
    paths = sorted(Path(directory).glob(f"*_{split}.h5"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one *_{split}.h5 in {directory}, found {len(paths)}")
    return paths[0]


def features(path, dataset):
    """Use a read-only mapping for contiguous local arrays. Compressed arrays load into RAM."""
    offset = dataset.id.get_offset()
    if (
        offset is not None
        and dataset.file.driver in {"sec2", "stdio", "windows"}
        and not dataset.external
    ):
        return np.memmap(path, dtype=dataset.dtype, mode="r", offset=offset, shape=dataset.shape)
    return dataset[:]


class Panel:
    """Rows may be unordered. Each item is one complete cross section of valid histories."""

    def __init__(self, path, purge=0):
        if purge < 0:
            raise ValueError("purge must be nonnegative")
        with h5py.File(path, "r") as f:
            self.x = features(path, f["x"])
            self.y = f["y"][:].astype(np.float32).reshape(-1)
            self.returns = f["original_returns"][:].astype(float).reshape(-1)
            dates = f["date_15min"].asstr()[:]
            tickers = f["ticker"].asstr()[:]
        if self.x.ndim != 2 or not self.x.shape[1] or self.x.dtype.kind != "f":
            raise ValueError("x must be a floating-point matrix of shape (rows, features)")
        n = len(self.x)
        if not n or any(a.shape != (n,) for a in (self.y, self.returns, dates, tickers)):
            raise ValueError("One date, ticker, y and original return are required per feature row")
        if not np.isfinite(self.y).all() or not np.isfinite(self.returns).all():
            raise ValueError("Provide finite targets and raw returns")
        t, self.times = pd.factorize(dates, sort=True)
        s, self.symbols = pd.factorize(tickers, sort=True)
        pd.to_datetime(self.times, format="%Y%m%d_%H%M%S")
        if any(len(v) != 15 or v[9:] not in SLOTS for v in self.times) or "" in self.symbols:
            raise ValueError("Expected YYYYMMDD_HHMMSS Chinese 15-minute bars and nonempty tickers")
        # Count observed trading days. Missing intraday slots still occupy calendar positions.
        days = pd.factorize(np.array([v[:8] for v in self.times]))[0]
        slots = days * len(SLOTS) + np.array([SLOTS.index(v[9:]) for v in self.times])
        grid = np.full((int(slots[-1]) + 1, len(self.symbols)), -1, dtype=np.int32)
        grid[slots[t], s] = np.arange(n, dtype=np.int32)
        if np.count_nonzero(grid >= 0) != n:
            raise ValueError("Duplicate (timestamp, ticker) rows")
        if len(grid) < HISTORY:
            raise ValueError("Split shorter than the 16-bar history")
        self.grid = np.lib.stride_tricks.sliding_window_view(grid, HISTORY, axis=0)
        self.valid = self.grid.min(axis=2) >= 0
        self.ends = np.flatnonzero(self.valid.sum(axis=1) >= 2)
        if purge:
            self.ends = self.ends[:-purge]
        if not len(self.ends):
            raise ValueError(
                "No eligible timestamps after history and purge. Check split length, ticker coverage and --purge-bars"
            )
        self.labels = self.times[np.searchsorted(slots, self.ends + HISTORY - 1)]

    def __len__(self):
        return len(self.ends)

    def rows(self, index):
        end = self.ends[index]
        return self.grid[end, self.valid[end]]

    def batch(self, index, device):
        rows = self.rows(index)
        x = self.x[rows]
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite features at {self.labels[index]}")
        return (
            torch.as_tensor(x, dtype=torch.float32, device=device),
            torch.as_tensor(self.y[rows[:, -1]], device=device),
        )

    def frame(self, predictions):
        rows = np.concatenate([self.rows(i)[:, -1] for i in range(len(self))])
        times, symbols = self.valid[self.ends].nonzero()
        return pd.DataFrame(
            dict(
                time=self.labels[times],
                ticker=self.symbols[symbols],
                target=self.y[rows],
                raw=self.returns[rows],
                prediction=predictions,
            )
        )
