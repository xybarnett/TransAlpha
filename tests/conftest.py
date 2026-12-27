"""Real observations only. Point TRANSALPHA_DATA to a local data root."""

import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from transalpha.config import data_root
from transalpha.data import split_file

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def market():
    source = data_root() / "processed" / "csi300"
    if not source.is_dir():
        pytest.skip("Set TRANSALPHA_DATA to the directory containing processed/csi300")
    # Copy unchanged rows from two training/validation days and three test days. No persistent test data.
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "processed" / "csi300"
        folder.mkdir(parents=True)
        for split in ("train", "val", "test"):
            path = split_file(source, split)
            with h5py.File(path, "r") as src, h5py.File(folder / path.name, "x") as dest:
                times = src["date_15min"][:20000]
                size = 48 if split == "test" else 32
                first = np.unique(times)[:size]
                mask = np.isin(times, first)
                rows = np.flatnonzero(mask)
                tickers = src["ticker"][rows]
                symbols, count = np.unique(tickers, return_counts=True)
                covered = symbols[count == len(first)][:8]
                assert len(covered) >= 2 and len(first) == size
                chosen = rows[np.isin(tickers, covered)]
                for key in ("ticker", "date_15min", "original_returns", "x", "y"):
                    dest.create_dataset(
                        key, data=src[key][chosen], compression="gzip" if key == "x" else None
                    )
        yield Path(temp)


@pytest.fixture(scope="session")
def priced_market(market, tmp_path_factory):
    """Copy only observed quotes matching the real test subset."""
    from transalpha.data import Panel
    from transalpha.prices import Prices

    source = data_root() / "processed/csi300/execution.h5"
    if not source.exists():
        pytest.skip("The portfolio tests require CSI 300 execution.h5")
    root = tmp_path_factory.mktemp("priced")
    folder = root / "processed/csi300"
    folder.mkdir(parents=True)
    for f in (market / "processed/csi300").glob("*.h5"):
        (folder / f.name).symlink_to(f)
    with (
        Panel(split_file(folder, "test")) as panel,
        h5py.File(source) as src,
        h5py.File(folder / "execution.h5", "x") as dest,
    ):
        i = src["time"].asstr()[:].searchsorted(panel.times)
        j = src["ticker"].asstr()[:].searchsorted(panel.symbols)
        grid = Prices(
            src["time"].asstr()[:][i],
            src["ticker"].asstr()[:][j],
            *(src[k][i][:, j] for k in ("open", "close", "traded")),
        )
        grid.validate(panel)
        dest.attrs["sha256"] = grid.fingerprint
        dest["time"] = grid.times.astype("S15")
        dest["ticker"] = grid.symbols.astype("S")
        dest["open"] = grid.opening
        dest["close"] = grid.close
        dest["traded"] = grid.traded
    return root
