"""Build and validate the execution grid separately from forecasting labels."""

import hashlib
import io
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd

from .config import reserve
from .data import Panel, split_file


@dataclass
class Prices:
    times: np.ndarray
    symbols: np.ndarray
    opening: np.ndarray
    close: np.ndarray
    traded: np.ndarray

    @property
    def fingerprint(self):
        digest = hashlib.sha256()
        for arr in (
            self.times.astype("S15"),
            self.symbols.astype("S"),
            self.opening,
            self.close,
            self.traded,
        ):
            digest.update(np.ascontiguousarray(arr))
        return digest.hexdigest()

    def validate(self, panel):
        if not np.array_equal(self.times, panel.times) or not np.array_equal(
            self.symbols, panel.symbols
        ):
            raise ValueError("Price grid differs from the test split")
        if len(self.times) != len(panel.row_index):
            raise ValueError("Execution requires a complete exchange clock")
        if any(x.shape != panel.row_index.shape for x in (self.opening, self.close, self.traded)):
            raise ValueError("Price dimensions differ from the test split")
        quoted = np.isfinite(self.opening)
        if (
            not np.array_equal(quoted, np.isfinite(self.close))
            or not quoted[panel.row_index >= 0].all()
            or (self.traded & ~quoted).any()
            or (self.opening[quoted] <= 0).any()
            or (self.close[quoted] <= 0).any()
        ):
            raise ValueError("Invalid or missing open/close prices for test stocks")


def price_file(directory):
    return directory / "execution.h5"


def load_prices(directory, panel):
    path = price_file(directory)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Install matching execution prices. For a released market, "
            "review the terms in transalpha download --help. If you agree, run "
            f"transalpha download --market {directory.name} --split execution --accept-data-license."
        )
    with h5py.File(path) as h:
        result = Prices(
            h["time"].asstr()[:],
            h["ticker"].asstr()[:],
            h["open"][:],
            h["close"][:],
            h["traded"][:].astype(bool),
        )
        if h.attrs["sha256"] != result.fingerprint:
            raise ValueError("Execution file checksum mismatch")
    result.validate(panel)
    return result


def _blocks(path, times, symbols):
    """Read this provider's unquoted, one-record-per-line numeric table in bounded blocks."""
    cols = ["date", "ticker", "OPEN_0", "CLOSE_0", "VOLUME_0", "returns"]
    with path.open("rb", buffering=8 * 1024**2) as stream:
        header = stream.readline()
        names = header.decode("utf-8-sig").strip().split(",")
        if not set(cols) <= set(names):
            raise ValueError(f"Expected columns {cols}")
        dt, tick = names.index("date"), names.index("ticker")
        stop = max(dt, tick) + 1
        buf = []
        for line in stream:
            row = line.split(b",", stop)
            if len(row) <= stop:
                raise ValueError("Malformed price CSV")
            if row[dt] in times and row[tick] in symbols:
                buf.append(line)
                if len(buf) == 100_000:
                    yield pd.read_csv(io.BytesIO(header + b"".join(buf)), usecols=cols)
                    buf.clear()
        if buf:
            yield pd.read_csv(io.BytesIO(header + b"".join(buf)), usecols=cols)


def prepare_prices(directory, source, dataset):
    """Key on both fields. Include quoted rows even when no prediction is eligible."""
    dest = price_file(directory)
    tmp = dest.with_suffix(".tmp")
    reserve(dest, tmp)
    with Panel(split_file(directory, "test"), dataset=dataset) as panel:
        times = pd.Index(panel.times)
        symbols = pd.Index(panel.symbols)
        shape = panel.row_index.shape
        grid = Prices(
            panel.times,
            panel.symbols,
            np.full(shape, np.nan),
            np.full(shape, np.nan),
            np.zeros(shape, bool),
        )
        seen = np.zeros(shape, bool)
        for block in _blocks(
            source, set(times.to_numpy().astype("S")), set(symbols.to_numpy().astype("S"))
        ):
            i, j = times.get_indexer(block.date), symbols.get_indexer(block.ticker)
            if (
                min(i.min(), j.min()) < 0
                or seen[i, j].any()
                or block.duplicated(["date", "ticker"]).any()
            ):
                raise ValueError("Duplicate or unknown price key")
            seen[i, j] = True
            grid.opening[i, j] = block.OPEN_0
            grid.close[i, j] = block.CLOSE_0
            grid.traded[i, j] = block.VOLUME_0 > 0
            rows = panel.row_index[i, j]
            used = rows >= 0
            if not np.allclose(
                block.returns.to_numpy()[used], panel.returns[rows[used]], atol=1e-12, rtol=0
            ):
                raise ValueError("Return labels disagree with the supplied split")
        grid.validate(panel)
        try:
            with h5py.File(tmp, "x") as h:
                h.attrs["sha256"] = grid.fingerprint
                h["time"] = grid.times.astype("S15")
                h["ticker"] = grid.symbols.astype("S")
                for k, arr in [
                    ("open", grid.opening),
                    ("close", grid.close),
                    ("traded", grid.traded),
                ]:
                    h.create_dataset(
                        k, data=arr, shuffle=True, compression="gzip", compression_opts=3
                    )
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Saved {dest} with {seen.sum():,} observations")
