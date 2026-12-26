[TransAlpha](../README.md) / Data · [Experiment guide](guide.md)

# Preprocessed panels

The [downloader](../srcs/download.py) resumes interrupted transfers, joins the release parts and checks their SHA-256 hashes. It also verifies the three assembled HDF5 files. No raw cross-section files are required.

```bash
market=csi500  # or csi300
transalpha download --market "$market"
transalpha download --market "$market" --verify-only
transalpha check --market "$market"
```

Set `TRANSALPHA_DATA` to the parent of `processed/` to use another disk. For checkpoint replay, download only `--split test`. The full `check` command requires all three splits.

```text
data/processed/
├── csi300/
│   ├── csi300_20210104_20230928_train.h5
│   ├── csi300_20231009_20231229_val.h5
│   └── csi300_20240102_20241231_test.h5
└── csi500/
    ├── csi500_20210104_20230928_train.h5
    ├── csi500_20231009_20231229_val.h5
    └── csi500_20240102_20241231_test.h5
```

| Market manifest | Train rows | Validation rows | Test rows | Scored rows | Test tickers |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CSI 300](../srcs/csi300.json) | 3,113,503 | 287,961 | 1,159,888 | 1,154,493 | 300 |
| [CSI 500](../srcs/csi500.json) | 5,106,086 | 478,605 | 1,929,674 | 1,917,830 | 499 |

The index names identify segments. Coverage follows the surviving observations. The CSI 500 test file contains 499 distinct tickers and some eligible cross sections have as few as 457 stocks.

## Preprocessing

The original `preprocess.py` read one HDF5 file per 15-minute cross section. The release combines these observations into three ready-to-use splits. No raw files are needed.

1. Filter by the segment’s ticker list, require positive `STATUS_0` and `TRADE10_0`, and drop missing `CLOSE_1` or nonfinite factors.
2. Clip each factor to its saved bounds (1st and 99th percentiles), then standardize across stocks at each timestamp.
3. Join the supplied forward returns by ticker and timestamp. Keep the original return and its cross-sectional z-score. Count each ticker’s observations, sort by timestamp and ticker, then write one file per split.

## HDF5 layout

Each row represents one stock at one timestamp. The examples below come from the first CSI 300 test row.

| Key | Shape and type | Meaning and example |
| --- | --- | --- |
| `date_15min` | `[N]` bytes | Exchange time, `20240102_094500` |
| `ticker` | `[N]` bytes | Stock identifier, `000001.SZ` |
| `x` | `[N, 400]` float32 | Factors in sorted column order, starting with `1.35063, −0.05139, −0.12401` |
| `y` | `[N, 1]` float64 | Standardized target, `−0.34451` |
| `original_returns` | `[N, 1]` float64 | Unscaled return for simulation, `−0.016044` |
| `filter_cond` | `[N]` int64 | Within split dates, `1` |
| `pos_cum` | `[N]` float64 | Running observation count for that ticker, `1` |

Inspect one row with [h5py](https://docs.h5py.org/en/stable/quick.html) without reading the entire factor matrix.

```python
from pathlib import Path
import h5py

path = next(Path("data/processed/csi500").glob("*_test.h5"))
with h5py.File(path) as f:
    print(f["x"].shape, f["x"].dtype)
    print(f["date_15min"][0], f["ticker"][0], f["x"][0, :3])
```

## Windowing

The [loader](../srcs/data.py) memory-maps contiguous feature arrays. It indexes observations by ticker and exchange slot, then forms a 16-bar window per eligible stock within one split. Missing intraday slots break that stock’s history. Each trading day has eight morning and eight afternoon slots.

Each 2024 test panel has 3,872 timestamps over 242 days. The first 15 supply history, leaving 3,857 scored intervals. Training and validation also exclude the last 32 eligible timestamps as a buffer.

## Return timing

The [paper](https://www.ijcai.org/proceedings/2026/0580.pdf#page=2) defines one-bar forward returns. The backtest matches a score at time $t$ with that row’s `original_returns`. For the risk estimate, the return at $t-1$ is assumed to be known by $t$.

The pooled Pearson correlation of returns for the same stock in consecutive test slots is **0.95163** for CSI 300 and **0.95257** for CSI 500, excluding pairs with missing observations. The files omit exit timestamps, so correlation alone cannot establish overlap. Overlapping labels could count a price move more than once and introduce future information into risk estimates. Interpret the portfolio metrics as simulations. Forecast metrics use cross-sectional scores and targets directly.

## Additional markets

For `csi1000`, `csi2000` or `full_market`, supply matching preprocessed files locally under `data/processed/<market>/` and change `--market`. Each split needs exactly one file ending in `_train.h5`, `_val.h5` or `_test.h5` as appropriate. The public downloader serves CSI 300 and CSI 500.
