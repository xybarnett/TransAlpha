<div align="center">

# TransAlpha

**Lightweight Design Empowers Stock Return Forecasting**

Xiao Yang · Carleton University · IJCAI 2026 Main Track

[![IJCAI 2026](https://img.shields.io/badge/IJCAI_2026-Paper-17365D?style=for-the-badge)](https://www.ijcai.org/proceedings/2026/0580.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-246B95?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-C1472C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![MIT](https://img.shields.io/badge/License-MIT-117865?style=for-the-badge)](LICENSE)

[Quick start](#quick-start) · [Data](#data) · [Experiments](#experiments) · [Models](#models) · [Evaluation](#evaluation) · [Historical replay](legacy/README.md) · [Citation](#citation)

</div>

TransAlpha ranks stocks at each 15-minute decision time. It separates market-wide factor movements from stock-specific signals, learns which observations in each stock’s history matter, and combines the last and strongest gated features into one forecast.

```mermaid
flowchart LR
    X["16 bars<br/>per stock"] --> C["Cross-sectional<br/>denoising"]
    C --> G["Projection and<br/>temporal gating"]
    G --> P["Last and max<br/>pooling"]
    P --> R["Score each<br/>stock"]
    classDef navy fill:#193553,stroke:#193553,color:#ffffff
    classDef blue fill:#def0fa,stroke:#4586a6,color:#112f48
    classDef jade fill:#dcf6ed,stroke:#1b8d75,color:#104c42
    class X,R navy
    class C,G blue
    class P jade
```

> [!IMPORTANT]
> **Use the installed package for new experiments.** The revised pipeline fixes mixed-ticker windows, prevents future samples from entering a batch, and uses one portfolio method for every model. These changes affect the scores. The [isolated replay guide](legacy/README.md) explains the original evaluation and its limitations.
>
> The paper uses proprietary factors. Supply your own authorized, preprocessed HDF5 files. The repository and pip package contain no market data, predictions, results or checkpoints.

<a id="quick-start"></a>
## 🚀 Quick start

### 1 · Install on Linux

Use Python 3.10 or newer. The commands below install from the repository in a [virtual environment](https://packaging.python.org/en/latest/tutorials/installing-packages/).

```bash
git clone https://github.com/xybarnett/TransAlpha.git
cd TransAlpha
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[plots]"
```

For NVIDIA GPUs, replace the CPU torch command with the appropriate command from the [PyTorch installer](https://pytorch.org/get-started/locally/). For a minimal installation without plotting, use `python -m pip install .` in the checkout, or install directly with `python -m pip install git+https://github.com/xybarnett/TransAlpha.git`.

### 2 · Locate the real inputs

Run from the checkout with the layout below. For a dataset on another volume, set `TRANSALPHA_DATA` to the directory containing `processed/`. Individual commands can override it with `--data /path/to/data`.

```bash
transalpha models
transalpha check --profile csi300
```

The check reads all three splits. It validates their timestamp order, dimensions and ticker histories, then reports eligible timestamps before the split buffer. If you only want to inspect the available commands, use `transalpha --help` without a dataset.

### 3 · Run one training epoch

```bash
transalpha run --profile csi300 --epochs 1 --device auto --out runs/first
```

This uses the **entire** CSI 300 split. The default device is CUDA when available and CPU otherwise. Choose a new output directory for each run.

| File under `runs/first/` | Contents |
| --- | --- |
| `config.json` and `history.jsonl` | Settings and validation history |
| `best.pt` | Checkpoint selected by validation MSE |
| `evaluation/metrics.json` | Forecast summary |
| `evaluation/intervals.csv` | Per-timestamp diagnostics |
| `evaluation/predictions.csv.gz` | Scores, labels, timestamps and tickers |

<a id="data"></a>
## 🗂️ Data

All inputs live under a single data root. Supply one file per required split. File prefixes can vary. The loader uses the suffixes `_train.h5`, `_val.h5` and `_test.h5`.

```text
data/
├── processed/
│   ├── csi300/
│   │   ├── csi300_20210104_20230928_train.h5
│   │   ├── csi300_20231009_20231229_val.h5
│   │   └── csi300_20240102_20241231_test.h5
│   └── csi500/                 # same three suffixes
├── public/                     # optional local reference files
└── legacy/                     # optional original artifacts for replay
```

The current experiments read only `processed/`. The six study splits total approximately 19 GiB. Keep them on local or mounted storage. The loader does not require raw factor files.

Each [HDF5](https://docs.h5py.org/en/stable/quick.html) file contains one row per unique timestamp and ticker. The model predicts the forward label already aligned with that row. Prepare the labels before running the package.

| Key | Shape | Contents |
| --- | --- | --- |
| `x` | `[N, F]` | Finite floating-point factors available at the decision time. The study uses 400. |
| `y` | `[N]` or `[N, 1]` | Forward return standardized across stocks at that timestamp |
| `original_returns` | `[N]` or `[N, 1]` | Forward return as a decimal fraction |
| `ticker` | `[N]` | Nonempty HDF5 strings such as `000001.SZ` |
| `date_15min` | `[N]` | Exchange-local strings such as `20240102_094500` |

- Use the same feature order and dimension across chronological, disjoint splits. Fit any preprocessing parameters using training data only.
- The loader sorts keys and constructs 16-bar histories for each ticker. It uses quarter-hour endpoints from 09:45 through 11:30 and 13:15 through 15:00. Histories can span observed trading days. A missing intraday bar interrupts a history. Supply a complete trading calendar in the input rows because entirely absent dates are treated as non-trading days.
- Each split starts with a fresh history. At least two stocks must have complete histories at an eligible timestamp. Contiguous local feature arrays are memory-mapped. Compressed arrays load into memory.
- Set `--purge-bars` to cover the forward label horizon. The real-data default discards the final 32 eligible timestamps of training and validation as a buffer. Verify the horizon with your data provider. The buffer is configurable because the HDF5 schema does not encode the label horizon.

<a id="experiments"></a>
## 🧪 Experiments

### Train and evaluate CSI 300

```bash
transalpha run --profile csi300 --model transalpha \
  --epochs 10 --seed 42 --device auto --out runs/csi300/transalpha
```

Use `--device cpu` or `--device cuda:0` to select a device. For CSI 500 use `--profile csi500` and a fresh output path. The [profiles](src/transalpha/profiles.json) also cover `csi1000`, `csi2000` and `full_market`. Profiles set TransAlpha width, dropout and optimizer parameters. They never download data.

### Tune without reading the test split

```bash
transalpha tune --profile csi300 --model transalpha \
  --rates 0.0001 0.0003 0.001 --epochs 5 --out runs/search
BEST=$(python -c 'import json; print(json.load(open("runs/search/trials.json"))[0]["checkpoint"])')
transalpha evaluate --checkpoint "$BEST" --out runs/held-out
```

Each trial starts from the same seed. The lowest validation MSE comes first in `trials.json`. To train a single model without evaluation, use `transalpha train` with the same options as `run`. The default patience is three epochs. Checkpoints are local PyTorch state dictionaries with run metadata. Only load files you trust.

### Repeat a selection on Linux

```bash
EPOCHS=3 DEVICE=cuda:0 scripts/run.sh data csi300 runs/selection \
  transalpha transalpha_no_csd transalpha_no_temporal gru
```

[run.sh](scripts/run.sh) creates one directory per model. [benchmark.sh](scripts/benchmark.sh) accepts the same first three arguments and runs all 18 models sequentially. Both accept `EPOCHS`, `DEVICE`, `PURGE_BARS` and `PYTHON`. The first argument is the data root. A full benchmark can take substantial time and disk space.

### Compare two runs

```bash
transalpha compare runs/selection/transalpha/evaluation \
  runs/selection/gru/evaluation --out runs/comparison
```

The comparison requires identical timestamp and ticker coverage. It writes a Pearson correlation matrix and a PDF heatmap with an average-linkage dendrogram. Use the `plots` extra for [Matplotlib](https://matplotlib.org/).

<a id="models"></a>
## 🧩 Models

The registry follows Tables 2 and 3 of the [paper](https://www.ijcai.org/proceedings/2026/580). These are the study’s adaptations for a single stock score. See the [model implementations](src/transalpha/models/) and [baseline settings](src/transalpha/models/baselines.json).

| Family | CLI identifiers |
| --- | --- |
| TransAlpha | `transalpha` · `transalpha_no_csd` · `transalpha_no_temporal` |
| Linear and dense | `dlinear` · `rlinear` · `tide` |
| Recurrent | `gru` · `deepar` |
| Convolutional | `tcn` · `modern_tcn` · `timesnet` |
| Attention | `informer` · `autoformer` · `patchtst` · `pyraformer` · `crossformer` · `itransformer` · `fedformer` |

Both ablations use the same [backbone](src/transalpha/models/core.py). The first bypasses cross-sectional denoising and the second bypasses temporal attention gating. TransAlpha uses a hybrid ranking, regression and correlation objective with a smooth gradient approximation for its hard denoising threshold. Baselines use MSE. DeepAR predicts the conditional mean with a zero target-history channel.

<a id="evaluation"></a>
## 📐 Evaluation

Each TransAlpha batch contains all eligible stocks at **one** timestamp. Training shuffles timestamps. Evaluation keeps chronological order. The two feature-expanding baselines, ModernTCN and iTransformer, process smaller groups within a timestamp to limit memory use.

| Statistic | Calculation |
| --- | --- |
| IC and Rank IC | Cross-sectional Pearson and tie-aware Spearman correlation, averaged over valid timestamps |
| ICIR and Rank ICIR | Mean divided by sample standard deviation across timestamps |
| Coverage | Observation, day, interval and valid correlation counts. Undefined statistics appear as `null`. |

<details>
<summary><b>Optional portfolio simulation</b> · Only for verified non-overlapping one-bar returns</summary>

Neighboring forward labels can overlap. Compounding them as consecutive investments would double-count exposure. The forecasting commands therefore omit portfolio metrics by default. Use this option only after confirming the raw returns cover a single bar.

```bash
transalpha evaluate --checkpoint runs/csi300/transalpha/best.pt \
  --one-bar-returns --cost-bps 5 --annual-days 242 --risk-free 0.02 \
  --out runs/portfolio
```

At every timestamp, stocks strictly above and below the median score share equal weights within their side. The long and short sides have exposures of +0.5 and −0.5. Median ties stay flat. A missing side puts the portfolio in cash. Costs apply to absolute changes in target weights including entry and final liquidation. Turnover is half that traded amount.

The simulator compounds net bar returns within each day. Annual return is the daily arithmetic mean times annual trading days. Sharpe uses daily excess returns over cash. Information ratio uses active daily returns against the equal-weight universe. Both ratios scale by the square root of annual trading days. Maximum drawdown starts from unit wealth and uses daily closes. This simplified simulation excludes market impact, borrow fees and weight drift.

</details>

### 🛠️ Development

```bash
python -m pip install -e ".[test,plots]"
python -m pytest -q
```

Integration tests read unchanged observations from the first two trading days of each local CSI 300 split. They use a temporary directory and skip when the CSI 300 directory is absent. Registry and missing-input checks run without data. Tests cover ticker histories, prediction inputs, ablations, gradients, checkpoint reload, tuning and cost arithmetic. The package uses [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [SciPy](https://scipy.org/), [h5py](https://www.h5py.org/) and [PyTorch](https://pytorch.org/). The [MIT license](LICENSE) covers the code.

<a id="citation"></a>
## 📚 Citation

[Proceedings](https://www.ijcai.org/proceedings/2026/580) · [PDF](https://www.ijcai.org/proceedings/2026/0580.pdf) · [DOI](https://doi.org/10.24963/ijcai.2026/580) · [BibTeX](https://www.ijcai.org/proceedings/2026/bibtex/580)

```bibtex
@inproceedings{ijcai2026p580,
  title     = {TransAlpha: Lightweight Design Empowers Stock Return Forecasting},
  author    = {Yang, Xiao},
  booktitle = {Proceedings of the Thirty-Fifth International Joint Conference on Artificial Intelligence, {IJCAI-26}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  editor    = {Diego Calvanese},
  pages     = {5209--5217},
  year      = {2026},
  month     = {8},
  note      = {Main Track},
  doi       = {10.24963/ijcai.2026/580},
  url       = {https://doi.org/10.24963/ijcai.2026/580}
}
```
