"""Preprocessed HDF5 split and single-timestamp sampling."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from .config import DEFAULTS

BLOCK_ROWS = 65536  # Bounded I/O for keys, predictions and model comparisons.


def _encode(dataset):
    """Keep only integer row codes and the unique strings, not millions of Python strings."""
    if dataset.ndim != 1 or not h5py.check_string_dtype(dataset.dtype):
        raise ValueError("Timestamps and tickers must be one-dimensional HDF5 strings")
    codes = np.empty(len(dataset), dtype=np.int32)
    names = {}
    for start in range(0, len(dataset), BLOCK_ROWS):
        local, keys = pd.factorize(dataset[start : start + BLOCK_ROWS])
        lookup = np.array([names.setdefault(key, len(names)) for key in keys], dtype=np.int32)
        codes[start : start + len(local)] = lookup[local]
    ordered = sorted(names)
    indices = np.empty(len(ordered), dtype=np.int32)
    for index, key in enumerate(ordered):
        indices[names[key]] = index
    return indices[codes], np.asarray([v.decode("utf8") for v in ordered])


class ChunkedFeatures:
    """Fetch requested rows from a chunked or compressed matrix, in physical order."""

    def __init__(self, path, dataset):
        self.path = path
        self.shape = dataset.shape
        self.ndim = dataset.ndim
        self.dtype = dataset.dtype
        self._file = None

    def __len__(self):
        return self.shape[0]

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __getitem__(self, rows):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        source = self._file["x"]
        flat = np.asarray(rows).ravel()
        order = flat.argsort()
        sorted_rows = flat[order]
        output = np.empty((len(flat), self.shape[1]), dtype=self.dtype)
        # Sequential slices avoid expensive HDF5 point selections on dense intervals.
        for group in np.split(np.arange(len(flat)), np.flatnonzero(np.diff(sorted_rows) > 16) + 1):
            first = int(sorted_rows[group[0]])
            last = int(sorted_rows[group[-1]]) + 1
            output[order[group]] = source[first:last][sorted_rows[group] - first]
        return output.reshape(*rows.shape, self.shape[1])


def split_file(directory, split):
    paths = sorted(Path(directory).glob(f"*_{split}.h5"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one *_{split}.h5 in {directory}, found {len(paths)}")
    return paths[0]


def features(path, dataset):
    """Use a read-only mapping for contiguous local arrays. Read other layouts lazily."""
    offset = dataset.id.get_offset()
    if (
        offset is not None
        and dataset.file.driver in {"sec2", "stdio", "windows"}
        and not dataset.external
    ):
        return np.memmap(path, dtype=dataset.dtype, mode="r", offset=offset, shape=dataset.shape)
    return ChunkedFeatures(path, dataset)


class Panel:
    """Rows may be unordered. Each item is one complete cross section of valid histories."""

    def __init__(self, path, purge=0, *, dataset=None, include_returns=True):
        spec = dataset or DEFAULTS["dataset"]
        history = spec["history"]
        clock = spec["slots"]
        if history < 1 or not clock or sorted(set(clock)) != clock:
            raise ValueError("Expected positive history and ordered, unique exchange times")
        if purge < 0:
            raise ValueError("purge must be nonnegative")
        with h5py.File(path, "r") as f:
            self.x = features(path, f["x"])
            self.y = f["y"][:].astype(np.float32).reshape(-1)
            self.returns = f["original_returns"][:].reshape(-1) if include_returns else None
            t, self.times = _encode(f["date_15min"])
            s, self.symbols = _encode(f["ticker"])
        if self.x.ndim != 2 or not self.x.shape[1] or self.x.dtype.kind != "f":
            raise ValueError("x must be a floating-point matrix of shape (rows, features)")
        n = len(self.x)
        if not n or any(a is not None and a.shape != (n,) for a in (self.y, self.returns, t, s)):
            raise ValueError("One date, ticker, y and original return are required per feature row")
        if not np.isfinite(self.y).all() or (
            self.returns is not None and not np.isfinite(self.returns).all()
        ):
            raise ValueError("Provide finite targets and original returns")
        pd.to_datetime(self.times, format="%Y%m%d_%H%M%S")
        if any(len(v) != 15 or v[9:] not in clock for v in self.times) or "" in self.symbols:
            raise ValueError(
                "Expected YYYYMMDD_HHMMSS configured exchange times and nonempty tickers"
            )
        # Count observed trading days. Missing intraday slots still occupy calendar positions.
        days = pd.factorize(np.array([v[:8] for v in self.times]))[0]
        slots = days * len(clock) + np.array([clock.index(v[9:]) for v in self.times])
        grid = np.full((int(slots[-1]) + 1, len(self.symbols)), -1, dtype=np.int32)
        grid[slots[t], s] = np.arange(n, dtype=np.int32)
        if np.count_nonzero(grid >= 0) != n:
            raise ValueError("Duplicate (timestamp, ticker) rows")
        if len(grid) < history:
            raise ValueError(f"Split shorter than the {history}-bar history")
        self.row_index = grid
        self.grid = np.lib.stride_tricks.sliding_window_view(grid, history, axis=0)
        self.valid = self.grid.min(axis=2) >= 0
        self.ends = np.flatnonzero(self.valid.sum(axis=1) >= 2)
        if purge:
            self.ends = self.ends[:-purge]
        if not len(self.ends):
            raise ValueError(
                "No eligible timestamps after history and purge. Check split length, ticker coverage and --purge-bars"
            )
        self.labels = self.times[np.searchsorted(slots, self.ends + history - 1)]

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

    def close(self):
        if isinstance(self.x, ChunkedFeatures):
            self.x.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def check_order(first, second, features):
    if second.times[0] <= first or second.x.shape[1] != features:
        raise ValueError("Expected chronological, disjoint splits with the same feature count")
