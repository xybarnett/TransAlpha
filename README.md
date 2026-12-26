<div align="center">

# TransAlpha

**Lightweight Design Empowers Stock Return Forecasting**

Xiao Yang · Carleton University · IJCAI 2026 Main Track

[![IJCAI 2026](https://img.shields.io/badge/IJCAI_2026-Paper-17365D?style=for-the-badge)](https://www.ijcai.org/proceedings/2026/0580.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-246B95?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-C1472C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![MIT](https://img.shields.io/badge/License-MIT-117865?style=for-the-badge)](LICENSE)

[Quick start](#quick-start) · [Data](#data) · [Tuning](#tuning) · [Training](#training) · [Evaluation](#evaluation) · [Ablations](#ablations) · [Visualization](#visualization) · [Citation](#citation)

</div>

TransAlpha ranks stocks every 15 minutes using 400 alpha factors. Each forecast combines the stock’s latest observations with information from other stocks at the same timestamp.

<a id="quick-start"></a>
## 1 · 🚀 Quick start

Run the examples in Bash with Python 3.10 or newer. Clone the current branch for the reporting and ablation commands. For NVIDIA GPUs, select the appropriate build from the [PyTorch installer](https://pytorch.org/get-started/locally/) in place of the CPU installation line.

```bash
git clone https://github.com/xybarnett/TransAlpha.git
cd TransAlpha
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[plots]"

transalpha download --market csi300
transalpha check --market csi300
```

The [CSI 300 release](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) is **7.03 GiB**. The [downloader](srcs/download.py) joins the three training parts, checks SHA-256 hashes and resumes interrupted transfers. If the files are already present, `transalpha download --verify-only` checks them offline. To use another disk, set `TRANSALPHA_DATA` to the parent of `processed/`.

| Location | Purpose |
| --- | --- |
| [`models/`](models/) | TransAlpha, its component switches and the 15 baselines |
| [`srcs/`](srcs/) | Data loader, experiment stages, reports and [shared defaults](srcs/defaults.json) |
| [`scripts/`](scripts/) | Linux launchers for the corresponding `transalpha` commands |
| [`legacy/`](legacy/README.md) | Historical calculations requiring private checkpoints or predictions |
| [`tests/`](tests/) | Pipeline checks using real CSI 300 observations |
| `checkpoints/`, `metrics/`, `predictions/`, `plots/` | Outputs under the chosen `--out` directory |

<a id="data"></a>
## 2 · 🗂️ Data

### From 15-minute cross sections to three splits

The original `preprocess.py` read one HDF5 file per 15-minute cross section. The release combines these observations into three ready-to-use splits. No raw files are needed.

1. Filter by the CSI 300 ticker list, require positive `STATUS_0` and `TRADE10_0`, and drop missing `CLOSE_1` or nonfinite factors.
2. Clip each factor to its saved bounds (1st and 99th percentiles), then standardize across stocks at each timestamp.
3. Join the supplied forward returns by ticker and timestamp. Keep the original return and its cross-sectional z-score. Count each ticker’s observations, sort by timestamp and ticker, then write one file per split.

```text
data/processed/csi300/
├── csi300_20210104_20230928_train.h5    3,113,503 rows
├── csi300_20231009_20231229_val.h5        287,961 rows
└── csi300_20240102_20241231_test.h5     1,159,888 rows
```

### Inside each [HDF5](https://docs.h5py.org/en/stable/quick.html) file

Each row represents one stock at one timestamp. The examples below come from the first test row.

| Key | Shape and type | Meaning and example |
| --- | --- | --- |
| `date_15min` | `[N]` bytes | Exchange time, `20240102_094500` |
| `ticker` | `[N]` bytes | Stock identifier, `000001.SZ` |
| `x` | `[N, 400]` float32 | Factors in sorted column order, starting with `1.35063, −0.05139, −0.12401` |
| `y` | `[N, 1]` float64 | Standardized target, `−0.34451` |
| `original_returns` | `[N, 1]` float64 | Unscaled return for simulation, `−0.016044` |
| `filter_cond` | `[N]` int64 | Within split dates, `1` |
| `pos_cum` | `[N]` float64 | Running observation count for that ticker, `1` |

The [loader](srcs/data.py) memory-maps the released factor matrix and builds 16-bar histories separately for each stock and split. Trading days have eight morning and eight afternoon bars. A missing intraday observation breaks that ticker’s history. The 2024 split has 3,872 timestamps across 242 days. After the first 15 warm-up bars, **3,857 cross sections** remain.

Other supported markets are `csi500`, `csi1000`, `csi2000` and `full_market`. Supply matching `*_train.h5`, `*_val.h5` and `*_test.h5` files in `data/processed/<market>/` and change `--market`. Only CSI 300 is distributed.

<a id="tuning"></a>
## 3 · 🎛️ Tune hyperparameters

Choose a model with `transalpha models`. Keep the following Bash variables for steps 3–5. The example compares six optimizer settings on training and validation data only.

```bash
study=(--market csi300 --model transalpha --seed 42 --out runs/tuned)
fit=(--device auto --epochs 10 --patience 3 --min-delta 0.00001)

scripts/tune.sh "${study[@]}" "${fit[@]}" \
  --rates 0.0001 0.0003 0.001 --weight-decays 0 0.00001
```

[The search](srcs/tune.py) resets the seed for every trial and ranks trials by their lowest validation MSE. It stores the trial history in `metrics/csi300/transalpha/seed-42/tuning.json` under the study root. It saves no trial weights.

Use `transalpha config` to inspect defaults. A partial JSON file passed with `--config` overrides them. `TRANSALPHA_DATA` overrides the data root, and command-line flags take priority. Use `--device cpu`, `cuda:0` or another visible GPU index to select a device explicitly.

<a id="training"></a>
## 4 · 🧠 Train the model

```bash
scripts/train.sh "${study[@]}" "${fit[@]}" --use-tuned
```

To skip tuning, replace `--use-tuned` with `--lr 0.001 --weight-decay 0`. Use a fresh `--out` root or seed for a new run. Stages protect existing outputs.

```mermaid
flowchart LR
    X["16 bars × 400 factors<br/>per stock"] --> C["Cross-sectional<br/>denoising"]
    C --> G["Projection and<br/>temporal gating"]
    G --> P["Smart Pooling<br/>last + maximum"]
    P --> R["One score<br/>per stock"]
    classDef navy fill:#193553,stroke:#193553,color:#ffffff
    classDef blue fill:#def0fa,stroke:#4586a6,color:#112f48
    classDef jade fill:#dcf6ed,stroke:#1b8d75,color:#104c42
    class X,R navy
    class C,G blue
    class P jade
```

[Training](srcs/train.py) shuffles timestamps and keeps all eligible stocks from one timestamp together. The final 32 eligible timestamps of training and validation are held out as a buffer. TransAlpha combines ranking, regression and correlation losses. Baselines use MSE.

Validation runs after every epoch. Training stops after three epochs without an MSE improvement larger than `0.00001` in this example. The lowest-MSE checkpoint goes to `checkpoints/csi300/transalpha/seed-42/best.pt`. The configuration and epoch history go under `metrics/`.

<a id="evaluation"></a>
## 5 · 📊 Evaluate and backtest

```bash
portfolio=(--horizon-bars 1 --cost-bps 10 --cost-mode closed)
scripts/evaluate.sh "${study[@]}" --device auto
scripts/backtest.sh "${study[@]}" "${portfolio[@]}"
```

[Evaluation](srcs/evaluate.py) restores the selected checkpoint and writes compressed scores under `predictions/`. IC and Rank IC average the Pearson and Spearman correlations across timestamps. ICIR and Rank ICIR divide those means by their sample standard deviations.

[The backtest](srcs/backtest.py) matches scores to `original_returns`. Stocks above and below the median split +50% and −50% exposure equally within each side. Median ties stay flat. The example charges 10 basis points on closed positions, including final liquidation. Turnover is half the absolute change in weights.

### CSI 300 comparison

This comparison uses the nine metrics from [IJCAI Table 3](https://www.ijcai.org/proceedings/2026/0580.pdf#page=7). We ran **14 models for one epoch** with seed 42 and default optimizer settings on the revised pipeline. Each scored the same 1,154,493 stock–timestamp pairs. The paper used the [historical pipeline](legacy/README.md).

> [!CAUTION]
> The simulation treats each supplied return as one 15-minute bar. The files contain no exit timestamps, and adjacent same-stock test returns have a correlation of 0.952. If the labels overlap, compounding them can count the same price changes repeatedly. Treat the portfolio columns as illustrative.

![CSI 300 forecast metrics and portfolio simulation across 14 models](plots/readme/results.png)

TransAlpha had the highest Rank IC (0.07282). All 14 information ratios (IR) were negative against the equal-weight universe. Annualized return (AR) is mean daily net return × 242. Sharpe uses a 2% annual risk-free rate. Maximum drawdown (MDD) measures the largest decline from a daily wealth peak.

<details>
<summary><b>Regenerate the comparison and its CSV</b></summary>

```bash
comparison=(--market csi300 --seed 42 --out runs/comparison)
models=(dlinear rlinear tide gru deepar tcn timesnet
        informer autoformer patchtst pyraformer crossformer fedformer transalpha)
for model in "${models[@]}"; do
  device=(--device auto)
  if [[ $model == gru || $model == timesnet ]]; then device=(--device cpu --threads 3); fi
  scripts/run.sh "${comparison[@]}" --model "$model" --epochs 1 "${device[@]}" || break
  scripts/backtest.sh "${comparison[@]}" --model "$model" "${portfolio[@]}" || break
done
scripts/report.sh "${comparison[@]}" --models "${models[@]}"
```

We used CPU for GRU and TimesNet and CUDA for the remaining models. `auto` falls back to CPU. Results can vary by device. To include the more expensive ModernTCN and iTransformer runs, replace the model list with `mapfile -t models < <(transalpha models --main)` before starting. Use `--chunk-size` to limit their memory use.

[The report](srcs/report.py) writes `metrics/csi300/seed-42/results.csv` and `plots/csi300/seed-42/results.png` under the comparison root. For parallel training, [benchmark.sh](scripts/benchmark.sh) accepts comma-separated `MODELS` and `DEVICES` lists, e.g. `MODELS=gru,tcn DEVICES=cuda:0,cuda:1 scripts/benchmark.sh --out runs/parallel`.

</details>

<a id="ablations"></a>
## 6 · 🔬 Ablate three components

```bash
scripts/ablations.sh --market csi300 --out runs/ablations --seed 42 \
  --device auto --epochs 1 --horizon-bars 1 --cost-mode closed --cost-bps 10
```

[The ablation runner](srcs/ablations.py) fits the full model and three variants with the same data, seed, optimizer and epoch budget. It evaluates the test split after all four fits. The first two removals correspond to [Table 2](https://www.ijcai.org/proceedings/2026/0580.pdf#page=6). The Smart Pooling comparison is new.

| Variant | IC | Rank IC | Δ Rank IC | Sharpe | Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full TransAlpha | 0.06075 | 0.07282 | — | 3.202 | 13.20% |
| Without cross-sectional denoising (CSD) | 0.05876 | 0.06893 | -0.00389 | 3.031 | 12.58% |
| Without temporal attention gating (TAG) | 0.05955 | 0.07014 | -0.00268 | 2.862 | 15.65% |
| Mean instead of Smart Pooling (SP) | 0.05475 | 0.06630 | -0.00652 | 3.077 | 2.75% |

Replacing Smart Pooling with a temporal mean gave the largest Rank IC drop (0.00652) and the lowest turnover (2.75%). This change also narrows the first output layer’s input from 128 to 64 features.

Full results and changes relative to TransAlpha are in `runs/ablations/metrics/csi300/seed-42/ablations.csv`. Omit the portfolio flags for forecast metrics alone.

<a id="visualization"></a>
## 7 · 🎨 Visualize prediction similarity

After running the comparison in step 5, reuse its model list and output root.

```bash
scripts/plot.sh "${comparison[@]}" --models "${models[@]}"
```

[The plotting code](srcs/plot.py) checks that stocks and timestamps match, then accumulates correlations in blocks. Both figures use the same model order. The heatmap shows Pearson correlations between scores. The dendrogram groups models by average linkage using distance `1 − correlation`.

![Pairwise correlations of CSI 300 predictions](plots/readme/heatmap.png)

TransAlpha’s closest match was Crossformer (Pearson **0.883**). Their branches join at distance **0.117** in the tree below.

![Average-linkage clustering of CSI 300 predictions](plots/readme/dendrogram.png)

PNG and PDF files are under `runs/comparison/plots/csi300/seed-42/`. The numeric matrix is under `runs/comparison/metrics/csi300/seed-42/correlations.csv`.

<details>
<summary><b>Development and historical replay</b></summary>

```bash
python -m pip install -e ".[test,plots]"
python -m pytest -q
```

Integration tests use unchanged rows from two trading days per split and skip when CSI 300 is absent. The [historical replay guide](legacy/README.md) explains why archived scores differ from the revised pipeline. Dependencies include [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [SciPy](https://scipy.org/), [h5py](https://www.h5py.org/), [PyTorch](https://pytorch.org/) and [Matplotlib](https://matplotlib.org/). The [MIT license](LICENSE) covers the code.

</details>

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
