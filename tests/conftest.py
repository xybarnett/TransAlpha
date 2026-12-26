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
    # Copy unchanged rows from two days per split. No persistent test data.
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "processed" / "csi300"
        folder.mkdir(parents=True)
        for split in ("train", "val", "test"):
            path = split_file(source, split)
            with h5py.File(path, "r") as src, h5py.File(folder / path.name, "x") as dest:
                times = src["date_15min"][:20000]
                first = np.unique(times)[:32]
                mask = np.isin(times, first)
                rows = np.flatnonzero(mask)
                tickers = src["ticker"][rows]
                symbols, count = np.unique(tickers, return_counts=True)
                covered = symbols[count == len(first)][:8]
                assert len(covered) >= 2 and len(first) == 32
                chosen = rows[np.isin(tickers, covered)]
                for key in ("ticker", "date_15min", "original_returns", "x", "y"):
                    dest.create_dataset(
                        key, data=src[key][chosen], compression="gzip" if key == "x" else None
                    )
        yield Path(temp)
