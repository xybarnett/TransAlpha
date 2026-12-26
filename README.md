<div align="center">

# TransAlpha

**Lightweight Design Empowers Stock Return Forecasting**

Xiao Yang · Carleton University · IJCAI 2026 Main Track

[![IJCAI 2026](https://img.shields.io/badge/IJCAI_2026-Paper-17365D?style=for-the-badge)](https://www.ijcai.org/proceedings/2026/0580.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-246B95?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-C1472C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![MIT](https://img.shields.io/badge/License-MIT-117865?style=for-the-badge)](LICENSE)

[Quick start](#quick-start) · [Data](#data) · [Tuning](#tuning) · [Training](#training) · [Evaluation](#evaluation) · [Ablations](#ablations) · [Portfolios](#portfolios) · [Visualization](#visualization) · [Citation](#citation)

</div>

TransAlpha ranks stocks every 15 minutes using 400 alpha factors. Each forecast combines the stock’s latest observations with information from other stocks at the same timestamp.

<a id="quick-start"></a>
## 1 · 🚀 Quick start

Run the examples in Bash with Python 3.10 or newer. For NVIDIA GPUs, select the appropriate build from the [PyTorch installer](https://pytorch.org/get-started/locally/) in place of the CPU installation line.

```bash
git clone https://github.com/xybarnett/TransAlpha.git
cd TransAlpha
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[plots,portfolio]"

transalpha download --market csi300
transalpha check --market csi300
```

The [CSI 300 data release](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) is **7.03 GiB**. The [downloader](srcs/download.py) joins the three training parts, checks SHA-256 hashes and resumes interrupted transfers. If the files are already present, `transalpha download --verify-only` checks them offline. To use another disk, set `TRANSALPHA_DATA` to the parent of `processed/`.

**Explore the [three-seed experiment](https://github.com/xybarnett/TransAlpha/releases/tag/v0.4.0)** · [Tables and plots](https://github.com/xybarnett/TransAlpha/releases/download/v0.4.0/csi300-results.zip) · [Best checkpoints](https://github.com/xybarnett/TransAlpha/releases/download/v0.4.0/csi300-checkpoints.zip) · [15-minute weights](https://github.com/xybarnett/TransAlpha/releases/download/v0.4.0/csi300-weights.zip)

| Location | Purpose |
| --- | --- |
| [`models/`](models/) | TransAlpha, its component switches and the 15 baselines |
| [`srcs/`](srcs/) | Data loader, experiment stages, reports and [shared defaults](srcs/defaults.json) |
| [`scripts/`](scripts/) | Linux launchers for the corresponding `transalpha` commands |
| [`legacy/`](legacy/README.md) | Historical calculations requiring private checkpoints or predictions |
| [`tests/`](tests/) | Pipeline checks using real CSI 300 observations |
| `checkpoints/`, `metrics/`, `predictions/`, `weights/`, `plots/` | Outputs under the chosen `--out` directory |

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

Choose a model with `transalpha models`. Keep the following Bash variables for steps 3–5 and 7. The example compares six optimizer settings on training and validation data only.

```bash
study=(--market csi300 --model transalpha --seed 42 --out runs/tuned)
fit=(--device auto --epochs 5 --patience 2 --min-delta 0.00001)

scripts/tune.sh "${study[@]}" "${fit[@]}" \
  --rates 0.0001 0.0003 0.001 --weight-decays 0 0.00001
```

[The search](srcs/tune.py) resets the seed for every trial and ranks trials by their highest mean validation Rank IC, breaking ties with IC. It stores the trial history in `metrics/csi300/transalpha/seed-42/tuning.json` under the study root. It saves no trial weights.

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

[Training](srcs/train.py) shuffles timestamps and keeps all eligible stocks from one timestamp together. The final 32 eligible timestamps of training and validation are held out as a buffer. TransAlpha combines ranking, regression and correlation losses. The baseline training objectives are unchanged. All models use Rank IC for selection.

Validate after each of **up to five epochs**. An improvement in validation Rank IC greater than `0.00001` resets patience. Two consecutive epochs without that improvement stop the run. The highest Rank IC wins, with IC breaking ties. The selected checkpoint goes to `checkpoints/csi300/transalpha/seed-42/best.pt`. The configuration and epoch history go under `metrics/`.

<a id="evaluation"></a>
## 5 · 📊 Evaluate and backtest

```bash
portfolio=(--horizon-bars 1 --cost-bps 10 --cost-mode closed)
scripts/evaluate.sh "${study[@]}" --device auto
scripts/backtest.sh "${study[@]}" "${portfolio[@]}"
```

[Evaluation](srcs/evaluate.py) restores the selected checkpoint and writes compressed scores under `predictions/`. IC and Rank IC average the Pearson and Spearman correlations across timestamps. ICIR and Rank ICIR divide those means by their sample standard deviations.

[The backtest](srcs/backtest.py) matches scores to `original_returns`. Stocks above and below the median split +50% and −50% exposure equally within each side. Median ties stay flat. This example charges 10 basis points on closed positions, including final liquidation. Turnover is half the absolute change in weights.

### CSI 300 · Three-seed comparison

Each model scored **1,154,493 stock–timestamp pairs** per seed in 2024. The table follows [IJCAI Table 3](https://www.ijcai.org/proceedings/2026/0580.pdf#page=7) and uses the equal-weight portfolio. It reports the arithmetic mean of each metric across seeds **42, 43 and 44**. These runs use the revised code and fixed optimizer settings. The [historical pipeline](legacy/README.md) is separate.

> [!CAUTION]
> The backtests treat each supplied return as one 15-minute bar. The files have no exit timestamps, and adjacent same-stock returns correlate at 0.952. Overlapping labels could count the same price movement repeatedly. The unusually large compounded gains below are simulations and should be interpreted cautiously.

<p align="center">
  <a href="plots/readme/results.png"><img width="680" src="plots/readme/results.png" alt="CSI 300 mean IC, Rank IC, ICIR, Rank ICIR and equal-weight portfolio metrics for 14 models"></a>
</p>

TransAlpha averaged **IC 0.06070 ± 0.00102** and **Rank IC 0.07157 ± 0.00593** across seeds. The ± values are sample standard deviations. TransAlpha led on IC, Rank IC and Rank ICIR (0.4151). GRU had the highest ICIR (0.3744).

Annualized return (AR) is the mean daily net return × 242. Information ratio (IR) uses the equal-weight universe as benchmark. Sharpe uses a 2% annual risk-free rate. Maximum drawdown (MDD) measures the largest decline from a daily wealth peak.

<details>
<summary><b>Run the full study or replay the 51 released checkpoints</b></summary>

The [study](srcs/study.py) trains 14 models and three ablations on each seed, restores each selected checkpoint, evaluates it and runs both portfolios. It also generates the figures in steps 5–8. The tuning example above is optional.

```bash
scripts/study.sh --market csi300 --seeds 42 43 44 --out runs/comparison \
  --device auto --epochs 5 --patience 2 --horizon-bars 1 --cost-bps 10 --cost-mode closed
```

For a faster replay, download [the checkpoints](https://github.com/xybarnett/TransAlpha/releases/download/v0.4.0/csi300-checkpoints.zip) to the repo root. Replay needs only the test split.

```bash
transalpha download --market csi300 --split test
python -m zipfile -e csi300-checkpoints.zip runs/replay
scripts/study.sh --market csi300 --seeds 42 43 44 --out runs/replay \
  --from-checkpoints --horizon-bars 1 --cost-bps 10 --cost-mode closed
```

Choose three to five unique seeds for a fresh study. Use `--models gru transalpha` for a smaller comparison. The [default list](srcs/defaults.json) omits ModernTCN and iTransformer because of their compute cost. Both remain available via `--models` and support `--chunk-size` to limit memory. We used CPU for GRU and TimesNet and CUDA for the others. Replay on another device can change scores slightly.

The [summary](srcs/summary.py) checks matching test keys, settings and seeds. Under `metrics/csi300/seeds-42-43-44/`, `per_seed.csv` contains individual results and selected epochs. The tables in `results.csv`, `ablations.csv` and `portfolios.csv` include means and sample standard deviations. If you ran each model and seed separately, use `scripts/summary.sh --out runs/comparison --market csi300` to build the same reports.

</details>

<a id="ablations"></a>
## 6 · 🔬 Ablate three components

```bash
scripts/ablations.sh --market csi300 --out runs/ablations --seed 42 \
  --device auto --epochs 5 --patience 2 --horizon-bars 1 --cost-mode closed --cost-bps 10
```

[The ablation runner](srcs/ablations.py) fits the full model and three variants under the same protocol for one seed. The table below uses **all three seeds** from step 5. Each Δ is paired with the full model on the same seed. The first two removals correspond to [Table 2](https://www.ijcai.org/proceedings/2026/0580.pdf#page=6).

| Variant | IC | Rank IC | Δ Rank IC | ICIR | Rank ICIR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full TransAlpha | 0.06070 | 0.07157 | — | 0.3621 | 0.4151 |
| Without cross-sectional denoising (CSD) | 0.05826 | 0.06854 | -0.00303 | 0.3419 | 0.3847 |
| Without temporal attention gating (TAG) | 0.05935 | 0.06930 | -0.00227 | 0.3580 | 0.4044 |
| Temporal mean instead of Smart Pooling | 0.05294 | 0.06543 | -0.00614 | 0.2974 | 0.3516 |

Replacing Smart Pooling with a temporal mean lowered Rank IC on all three seeds. This change also narrows the output head’s input from 128 to 64 features.

<a id="portfolios"></a>
## 7 · ⚖️ Optimize the portfolio and compare P&L

```bash
scripts/optimize.sh "${study[@]}" "${portfolio[@]}" --lookback 64 \
  --risk-aversion 250 --turnover-penalty 100 --max-weight 0.01
```

At every eligible 15-minute timestamp, [the optimizer](srcs/optimize.py) solves a [quadratic program](https://www.cvxpy.org/examples/basic/quadratic_program.html) with [CVXPY](https://www.cvxpy.org/) and [Clarabel](https://clarabel.org/). Both strategies hold **50% long and 50% short** using the same median split and exit fees. The optimizer caps each stock at 1% of capital. Both strategies stay in cash if either side is empty.

$$
\max_w\quad z_t^\top w - \frac{\lambda}{2}\sum_i d_{i,t}w_i^2
- \frac{\eta}{2}\lVert w-w_{t-1}\rVert_2^2
$$

- The signal $z_t$ is the cross-sectional z-score of the current forecast.
- The risk penalty ($\lambda = 250$) uses each stock’s return variance over **up to 64 completed bars**, divided by the median positive variance. Missing estimates use median risk and relative variances have a floor of 0.05.
- The last term ($\eta = 100$) penalizes weight changes. Fees are deducted separately from realized returns. The simulation assumes the previous bar’s return is known at rebalance time. Label overlap would also affect this risk estimate.

| TransAlpha · Mean of three seeds | AR | IR | Sharpe | MDD | Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal weights | 314.7% | -1.513 | 3.638 | 52.8% | 12.37% |
| CVXPY | 389.7% | -1.416 | 4.134 | 37.3% | 11.50% |

<p align="center">
  <a href="plots/readme/pnl.png"><img width="680" src="plots/readme/pnl.png" alt="Simulated cumulative net P&L of equal-weight and CVXPY portfolios by CSI 300 model"></a>
</p>

Blue shows equal weights and green shows CVXPY. Each line averages the three daily cumulative P&L paths. Within each seed, net returns compound from one unit of capital. Individual charts in `plots/csi300/seeds-42-43-44/pnl/` shade the range across seeds. [Download all charts and daily paths](https://github.com/xybarnett/TransAlpha/releases/download/v0.4.0/csi300-results.zip).

<details>
<summary><b>Read the weights of every stock at a timestamp</b></summary>

The study writes a compressed HDF5 file for each model and seed. Its `equal` and `optimized` matrices have 3,857 rows and 300 columns. An absent or median-tied stock has zero weight. The two ledgers are `portfolio.csv.gz` and `optimized.csv.gz` in the corresponding metrics directory.

```python
import h5py
import pandas as pd

path = "runs/comparison/weights/csi300/transalpha/seed-42/weights.h5"  # runs/replay for checkpoint replay
with h5py.File(path) as h:
    i = 0
    print(h["time"].asstr()[i])
    print(pd.DataFrame({k: h[k][i] for k in ("equal", "optimized")},
                       index=h["ticker"].asstr()[:]))
```

</details>

<a id="visualization"></a>
## 8 · 🎨 Visualize prediction similarity

[The plotting code](srcs/plot.py) computes Pearson correlations between aligned predictions in blocks. The study averages the three correlation matrices, then uses average linkage on `1 − correlation`. Both plots use the same model order. Click a figure to enlarge it.

<p align="center">
  <a href="plots/readme/heatmap.png"><img width="345" src="plots/readme/heatmap.png" alt="Mean prediction correlations"></a>
  <a href="plots/readme/dendrogram.png"><img width="330" src="plots/readme/dendrogram.png" alt="Average-linkage tree"></a>
</p>

TransAlpha’s closest match was Informer (mean Pearson **0.776**). To compare a subset after the full study, select one seed.

```bash
scripts/report.sh --market csi300 --seed 42 --out runs/comparison --models transalpha gru tcn
scripts/plot.sh --market csi300 --seed 42 --out runs/comparison --models transalpha gru tcn
```

<details>
<summary><b>Development and historical replay</b></summary>

```bash
python -m pip install -e ".[test,plots,portfolio]"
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
