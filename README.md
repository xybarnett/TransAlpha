<div align="center">

# TransAlpha

**Lightweight Design Empowers Stock Return Forecasting**

Xiao Yang · Carleton University · IJCAI 2026 Main Track

[![IJCAI 2026](https://img.shields.io/badge/IJCAI_2026-Paper-17365D?style=for-the-badge)](https://www.ijcai.org/proceedings/2026/0580.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-246B95?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-C1472C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![MIT](https://img.shields.io/badge/License-MIT-117865?style=for-the-badge)](LICENSE)

[Quick start](#quick-start) · [CSI 300 download](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) · [Data](#data) · [Experiments](#experiments) · [Models](#models) · [Evaluation](#evaluation) · [Historical replay](legacy/README.md) · [Citation](#citation)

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
> **Use the installed package for new experiments.** The revised pipeline constructs ticker histories, keeps each batch within a timestamp and uses the same portfolio rules for every model. These changes affect the scores. The [isolated replay guide](legacy/README.md) explains the original evaluation and its limitations.
>
> The [v0.2.0 release](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) includes the preprocessed CSI 300 training, validation and test splits. Download them separately after installation. All other markets require your own compatible preprocessed files. Checkpoints, predictions and results stay local.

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

### 2 · Download and check CSI 300

The download is **7.03 GiB**. Skip the download if you already have the three splits. The source ZIP and pip installation contain only code and supporting files. Only the explicit download command accesses the release. Training and evaluation work offline.

Run from the checkout with the layout below. For a dataset on another volume, set `TRANSALPHA_DATA` to the directory containing `processed/`. Individual commands can override it with `--data /path/to/data`.

```bash
transalpha models
transalpha download --market csi300
transalpha check --market csi300
```

The downloader streams the three training parts into one file and verifies SHA-256 hashes for each part and each complete split. If interrupted, rerun the same command to resume. Existing files are checked and never replaced. Use `transalpha download --verify-only` for an offline integrity check or `--split test` to fetch just the test split.

The check reads all three splits. It validates their timestamp order, dimensions and ticker histories, then reports eligible timestamps before the split buffer. If you only want to inspect the available commands, use `transalpha --help` without a dataset.

### 3 · Train and evaluate one epoch

```bash
transalpha run --market csi300 --model transalpha --epochs 1 --seed 42 --device auto
```

This reads the full training and validation splits, saves the best checkpoint and evaluates it once on the test split. For new runs, change the seed or use a separate root with `--out runs/second`. Stages refuse to overwrite their own files.

| Directory | Contents for the example |
| --- | --- |
| `checkpoints/csi300/transalpha/seed-42/` | Best validation checkpoint, `best.pt` |
| `metrics/csi300/transalpha/seed-42/` | Configuration, epoch history, forecast summary and compressed interval metrics |
| `predictions/csi300/transalpha/seed-42/` | Compressed `scores.h5` with ordered timestamp and ticker keys |
| `plots/csi300/seed-42/` | Separate heatmap and dendrogram PDFs after model comparison |

Every output directory is relative to `--out`, which defaults to the working directory. Keep the root, market, model and seed consistent across stages.

<a id="data"></a>
## 🗂️ Data

The [release assets](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) contain five data files. For a manual installation on Linux, download all five and `SHA256SUMS` into an empty `data/processed/csi300/` directory. Run the following from the project root.

```bash
(
  set -o noclobber
  cd data/processed/csi300 || exit 1
  sha256sum -c SHA256SUMS &&
    cat csi300_20210104_20230928_train.h5.part0{1,2,3} > csi300_20210104_20230928_train.h5
)
transalpha download --market csi300 --verify-only
```

Manual assembly requires a further 4.80 GiB of working space. The [download command](srcs/download.py) avoids this extra copy.

All inputs live under a single data root. Supply one file per required split. File prefixes can vary. The loader uses the suffixes `_train.h5`, `_val.h5` and `_test.h5`.

```text
data/
├── processed/
│   ├── csi300/
│   │   ├── csi300_20210104_20230928_train.h5
│   │   ├── csi300_20231009_20231229_val.h5
│   │   └── csi300_20240102_20241231_test.h5
│   └── csi500/                 # same three suffixes
└── legacy/                     # optional original artifacts for replay
```

The current experiments read only `processed/`. For CSI 300 and CSI 500 together, allow approximately 19 GiB for the six preprocessed splits. Only supply the segments you plan to run.

Each [HDF5](https://docs.h5py.org/en/stable/quick.html) file contains one row per unique timestamp and ticker. The model predicts the forward label already aligned with that row. The package reads these labels directly from the preprocessed split.

| Key | Shape | Contents |
| --- | --- | --- |
| `x` | `[N, F]` | Finite floating-point factors available at the decision time. The study uses 400. |
| `y` | `[N]` or `[N, 1]` | Forward return standardized across stocks at that timestamp |
| `original_returns` | `[N]` or `[N, 1]` | Forward return as a decimal fraction |
| `ticker` | `[N]` | Nonempty HDF5 strings such as `000001.SZ` |
| `date_15min` | `[N]` | Exchange-local strings such as `20240102_094500` |

- Use the same feature order and dimension across chronological, disjoint splits. Fit any preprocessing parameters using training data only.
- The loader sorts keys and constructs 16-bar histories for each ticker. It uses quarter-hour endpoints from 09:45 through 11:30 and 13:15 through 15:00. Histories can span observed trading days. A missing intraday bar interrupts a history. Supply a complete trading calendar in the input rows because entirely absent dates are treated as non-trading days.
- Each split starts with a fresh history. At least two stocks must have complete histories at an eligible timestamp. Contiguous local feature arrays are memory-mapped. For compressed arrays the loader reads only the row ranges needed by each batch.
- Set `--purge-bars` to cover the forward label horizon. The default discards the final 32 eligible timestamps of training and validation as a buffer. Verify the horizon before setting this value. The HDF5 schema does not encode it.

<a id="experiments"></a>
## 🧪 Experiments

### Configure once

[**srcs/defaults.json**](srcs/defaults.json) contains the experiment, market profiles, baseline architectures, optimizer settings, denoising parameters, loss weights, trading clock, tuning grid and portfolio assumptions. Use `transalpha config` to print the installed defaults. Supply a partial override with `--config` on each command. Unknown keys are rejected.

Settings are applied in this order, with later values taking priority.

1. Packaged defaults
2. Local JSON file
3. `TRANSALPHA_DATA` for the data root
4. Command-line flags

For example, save these settings as `experiment.json` in your working directory.

```json
{
  "experiment": {
    "market": "csi300",
    "model": "transalpha",
    "seed": 17,
    "device": "auto",
    "out": "runs/study"
  },
  "training": {"epochs": 10, "patience": 3, "min_delta": 0.00001, "purge_bars": 32},
  "tuning": {"rates": [0.0001, 0.0003, 0.001], "weight_decays": [0.0, 0.00001]}
}
```

Supported markets are `csi300`, `csi500`, `csi1000`, `csi2000` and `full_market`. Each uses its own folder under `processed/`. The market controls the TransAlpha profile. Baselines use the `baselines` and `baseline_optimizer` sections. The older `--profile` spelling remains available.

### Control each stage

All launchers in [scripts/](scripts/) use the active Python interpreter, or `PYTHON` if set. Each forwards options to the corresponding CLI command. For example, `scripts/train.sh --help` and `transalpha train --help` show the same controls.

| Stage | Linux launcher | Key controls |
| --- | --- | --- |
| Download or verify CSI 300 | [download.sh](scripts/download.sh) | `--data`, `--split`, `--verify-only` |
| Inspect splits | [check.sh](scripts/check.sh) | `--data`, `--market` |
| Tune optimizer | [tune.sh](scripts/tune.sh) | `--rates`, `--weight-decays`, `--epochs`, `--patience`, `--min-delta` |
| Fit | [train.sh](scripts/train.sh) | `--use-tuned` or `--lr`, `--clip-norm`, `--purge-bars` |
| Score | [evaluate.sh](scripts/evaluate.sh) | Best checkpoint by default or `--checkpoint` |
| Simulate | [backtest.sh](scripts/backtest.sh) | `--horizon-bars`, `--cost-bps`, `--annual-days`, `--risk-free` |
| Compare | [plot.sh](scripts/plot.sh) | `--models`, `--market`, `--seed` |
| Fit and score | [run.sh](scripts/run.sh) | Same settings as training |
| Batch experiments | [benchmark.sh](scripts/benchmark.sh) | `MODELS`, `DEVICES` and training options |

Training, tuning and evaluation support `--device cpu`, `--device cuda:0`, another visible GPU index or `--device auto`. Use `--threads` to limit PyTorch CPU threads. The seed controls initialization and shuffling. At later stages the seed selects the saved experiment. Backtests and plots run on CPU and reuse saved scores.

### Tune → train → evaluate

```bash
scripts/check.sh --config experiment.json
scripts/tune.sh --config experiment.json
scripts/train.sh --config experiment.json --use-tuned
scripts/evaluate.sh --config experiment.json
```

Tuning reuses the same training and validation panels across trials. It saves only `tuning.json` with the tested rates and weight decays, best epochs and validation errors. The test split stays closed. Training with `--use-tuned` reads the winning pair and fits from the selected seed. To skip tuning, omit that option or supply `--lr` and `--weight-decay`. Omitting the weight decay grid keeps the market or baseline default.

Training and tuning stop when validation MSE fails to improve by more than `--min-delta` for `--patience` epochs. Training retains a single checkpoint with the lowest observed MSE. Evaluation restores its architecture, feature count and history. If you supply `--checkpoint`, any model, market or seed specified in your JSON or command must match the saved run. Only load trusted checkpoints.

### Compare models and markets

```bash
# Add a second model to the same study and compare predictions
scripts/run.sh --config experiment.json --model gru
scripts/plot.sh --config experiment.json --models transalpha gru

# Use a separate market with the same settings
scripts/run.sh --config experiment.json --market csi500
```

The [plotting module](srcs/plot.py) checks identical timestamp and ticker coverage and accumulates Pearson correlations in blocks. It writes `heatmap.pdf` and `dendrogram.pdf` under `plots/`, with the correlation matrix under `metrics/<market>/seed-<seed>/`. Install the `plots` extra for [Matplotlib](https://matplotlib.org/).

To run the entire registry sequentially, use `scripts/benchmark.sh --market csi300 --out runs/benchmark`. For multiple GPUs, distribute independent models across devices. Each worker processes one model at a time.

```bash
MODELS=transalpha,gru,dlinear,tcn DEVICES=cuda:0,cuda:1 \
  scripts/benchmark.sh --market csi300 --epochs 5 --out runs/multi
```

<a id="models"></a>
## 🧩 Models

The registry follows Tables 2 and 3 of the [paper](https://www.ijcai.org/proceedings/2026/580). These are the study’s adaptations for a single stock score. See the [model implementations](models/) and [baseline settings](srcs/defaults.json).

| Family | CLI identifiers |
| --- | --- |
| TransAlpha | `transalpha` · `transalpha_no_csd` · `transalpha_no_temporal` |
| Linear and dense | `dlinear` · `rlinear` · `tide` |
| Recurrent | `gru` · `deepar` |
| Convolutional | `tcn` · `modern_tcn` · `timesnet` |
| Attention | `informer` · `autoformer` · `patchtst` · `pyraformer` · `crossformer` · `itransformer` · `fedformer` |

Both ablations use the same [backbone](models/transalpha.py). The first bypasses cross-sectional denoising and the second bypasses temporal attention gating. TransAlpha uses a hybrid ranking, regression and correlation objective with a smooth gradient approximation for its hard denoising threshold. Baselines use MSE. DeepAR predicts the conditional mean with a zero target-history channel.

<a id="evaluation"></a>
## 📐 Evaluation

Each TransAlpha batch contains all eligible stocks at **one** timestamp. Training shuffles timestamps. Evaluation keeps chronological order. ModernTCN and iTransformer use `--chunk-size` to limit feature expansion within a timestamp. Evaluation moves scores to CPU one timestamp at a time and stores no duplicate features or returns.

| Statistic | Calculation |
| --- | --- |
| IC and Rank IC | Cross-sectional Pearson and tie-aware Spearman correlation, averaged over valid timestamps |
| ICIR and Rank ICIR | Mean divided by sample standard deviation across timestamps |
| Coverage | Observation, day, interval and valid correlation counts. Undefined statistics appear as `null`. |

<details>
<summary><b>Portfolio simulation</b> · Confirm the return horizon first</summary>

The preprocessed labels can overlap. The package requires a verified, fixed number of trading bars per forward return. The horizon must divide the number of bars in a session. If the label horizon varies or is unknown, stop at forecast evaluation.

For a dataset that **really has one-bar returns**, run the following after the study above.

```bash
scripts/backtest.sh --config experiment.json --horizon-bars 1 \
  --cost-bps 5 --annual-days 242 --risk-free 0.02
```

The backtest reads saved scores and matches them to original returns in the preprocessed test split. It spaces entries by at least the specified horizon. It writes `backtest.json` and `portfolio.csv.gz` alongside the evaluation metrics. At every rebalance, stocks strictly above and below the median score share equal weights within their side. The long and short sides have exposures of +0.5 and −0.5. Median ties stay flat. A missing side puts the portfolio in cash. Costs apply to absolute changes in target weights including entry and final liquidation. Turnover is half that traded amount.

The simulator groups net holding-period returns by entry date and compounds them within each day. Annual return is the daily arithmetic mean times annual trading days. Sharpe uses daily excess returns over cash. Information ratio uses active daily returns against the equal-weight universe. Both ratios scale by the square root of annual trading days. Maximum drawdown starts from unit wealth and uses daily closes. This simplified simulation excludes market impact, borrow fees and weight drift.

</details>

### 🛠️ Development

`models/` contains the architectures. The [CLI](srcs/cli.py) dispatches to [tuning](srcs/tune.py), [training](srcs/train.py), [evaluation](srcs/evaluate.py), [backtesting](srcs/backtest.py) and [plotting](srcs/plot.py). The historical implementation remains separate in [legacy/](legacy/README.md).

```bash
python -m pip install -e ".[test,plots]"
python -m pytest -q
```

Integration tests read unchanged observations from the first two trading days of each local CSI 300 split. They use a temporary directory and skip when the CSI 300 directory is absent. Registry and missing-input checks run without data. Tests cover ticker histories, prediction inputs, ablations, gradients, checkpoint reload, tuning and cost arithmetic. The package uses [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [SciPy](https://scipy.org/), [h5py](https://www.h5py.org/) and [PyTorch](https://pytorch.org/). The [MIT license](LICENSE) applies to the code. The CSI 300 files are distributed separately.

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
