# TransAlpha

**Lightweight Design Empowers Stock Return Forecasting**

Xiao Yang · Carleton University · [IJCAI 2026 Main Track](https://www.ijcai.org/proceedings/2026/580) · [Paper](https://www.ijcai.org/proceedings/2026/0580.pdf) · [Releases](https://github.com/xybarnett/TransAlpha/releases)

TransAlpha ranks stocks every 15 trading minutes using 16 bars of history and 400 factors per stock. This public study evaluates 14 models and three component ablations on the CSI 300 and CSI 500 in 2024. Each model is trained with five seeds.

[Quick start](#step-1--quick-start) · [Checkpoints](#step-2--evaluate-a-released-checkpoint) · [Train](#step-3--train) · [Forecasts](#step-4--forecast-metrics) · [Median spread](#median-spread) · [Portfolios](#step-5--portfolio-performance) · [Similarity](#step-6--prediction-similarity) · [P&L](#step-7--cumulative-pl) · [Citation](#citation)

## Step 1 — Quick Start

To inspect the results without running Python, start with [forecast accuracy](#step-4--forecast-metrics). For inference, install the package and proceed to Step 2. For a new fit, go directly to Step 3 after installation.

### Install

Use Bash and Python 3.10 or later. The following commands install the CPU build of PyTorch. For CUDA, replace the PyTorch command with the [appropriate installation command](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/xybarnett/TransAlpha.git
cd TransAlpha
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[plots,portfolio]"
python -m pip check
transalpha models
```

### Data and preprocessing

The public workflow starts with preprocessed HDF5 files. Raw cross sections are private. Each row represents one stock at one timestamp. Preprocessing filters unavailable observations, clips each factor at saved percentile bounds and standardizes it across stocks at each timestamp. The panel retains both the supplied forward return and its cross-sectional z-score.

| Asset | CSI 300 | CSI 500 | When to use it |
| --- | --- | --- | --- |
| Preprocessed panels | [v0.2.0](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) | [v0.5.0](https://github.com/xybarnett/TransAlpha/releases/tag/v0.5.0) | Test for replay. Add train and validation for fitting. |
| Model checkpoints | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0/csi300-checkpoints.zip) | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0/csi500-checkpoints.zip) | Evaluate a saved fit |
| Execution prices | [HDF5](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi300-execution.h5) | [HDF5](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi500-execution.h5) | Simulate trades from saved scores |
| Target weights | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi300-weights.zip) | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi500-weights.zip) | Inspect the `optimized` weights |
| Results | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi300-results.zip) | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi500-results.zip) | Inspect metrics, ledgers and figures |

The training period runs from 4 January 2021 to 28 September 2023, validation from 9 October to 29 December 2023, and testing from 2 January to 31 December 2024. The downloader assembles the release parts and verifies their hashes. By default it writes to `data/processed/<market>/`. Set `TRANSALPHA_DATA` to the parent of `processed/` to use another disk.

For a full study, download one market and verify all four files locally. Step 2 needs only the test panel.

```bash
market=csi300  # or csi500
transalpha download --market "$market"
transalpha download --market "$market" --verify-only
```

[Data fields and timing](docs/data.md) · [Download and verify](docs/data.md#download-and-verify) · [Project layout](docs/guide.md#project-layout)

## Step 2 — Evaluate a Released Checkpoint

Run the example from the repository root after activating the environment. It downloads the test split and the market checkpoint archive, then evaluates TransAlpha with seed 42. For CSI 500, set `market=csi500`. Choose a fresh output directory on each run.

```bash
(
  set -euo pipefail
  market=csi300
  out="runs/quick-$market"
  mkdir -p runs
  mkdir "$out"
  transalpha download --market "$market" --split test
  base=https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0
  file="$market-checkpoints.zip"
  curl -fsSL "$base/$file" -o "$out/$file"
  (cd "$out" && curl -fsSL "$base/SHA256SUMS" | awk -v f="$file" '$2 == f' | sha256sum -c -)
  python -m zipfile -e "$out/$file" "$out"
  scripts/evaluate.sh --market "$market" --model transalpha --seed 42 --device auto --out "$out"
  cat "$out/metrics/$market/transalpha/seed-42/evaluation.json"
)
```

The archive contains 85 checkpoints for the selected market. The example loads one `best.pt` and writes `scores.h5` under `predictions/<market>/transalpha/seed-42/` in the output directory. The matching metrics folder contains `evaluation.json` and `intervals.csv.gz`. [Replay the full set of checkpoints](docs/guide.md#checkpoint-replay).

## Step 3 — Train

### Optional hyperparameter tuning

The 170 released fits used fixed profiles. The table lists the recorded learning rates and weight decays. The optional grid search below illustrates a separate experiment. The release contains no trial logs establishing a search optimum for these fits.

| Models | Market | Learning rate | Weight decay |
| --- | --- | ---: | ---: |
| DLinear, RLinear, TiDE | Both | 0.001 | 0 |
| GRU, DeepAR, TCN, TimesNet | Both | 0.001 | 0 |
| Informer, Autoformer, PatchTST | Both | 0.001 | 0 |
| Pyraformer, Crossformer, FEDformer | Both | 0.001 | 0 |
| TransAlpha | CSI 300 | 0.001 | 0 |
| TransAlpha | CSI 500 | 0.00003 | 0.000001 |

By default, the tuner searches learning rates 0.0001, 0.0003 and 0.001. An empty decay list retains the profile value. Each trial starts from the same seed. The highest mean validation Rank IC wins, with validation IC breaking ties.

### Fit and evaluate one model

Leave `tune=no` to use the released settings. Set `tune=yes` to run the six-point example grid and read the selected pair from `tuning.json`.

```bash
(
  set -euo pipefail
  market=csi300
  model=transalpha
  seed=42
  device=auto
  tune=no
  out="runs/fit-$market-$model-$seed-$tune"
  for split in train val test; do
    transalpha download --market "$market" --split "$split"
  done
  transalpha check --market "$market"
  run=(--market "$market" --model "$model" --seed "$seed" --device "$device" --out "$out")
  fit=(--epochs 5 --patience 2)
  selected=()
  if [[ "$tune" == yes ]]; then
    scripts/tune.sh "${run[@]}" "${fit[@]}" --rates 0.00003 0.0001 0.001 --weight-decays 0 0.000001
    selected=(--use-tuned)
  fi
  scripts/train.sh "${run[@]}" "${fit[@]}" "${selected[@]}"
  scripts/evaluate.sh "${run[@]}"
)
```

TransAlpha uses hidden widths of 64 and 128 for CSI 300 and CSI 500, respectively. Both profiles use Adam and 0.5 dropout. Training runs for at most five epochs with patience two. Early stopping uses a Rank IC improvement threshold of 0.00001. Checkpoint selection retains the highest validation score, including smaller improvements.

[Architecture · light](plots/readme/architecture.png) · [dark](plots/readme/architecture-dark.png) · [Released settings](docs/guide.md#released-settings) · [Forward pass](docs/guide.md#forward-pass)

### Reproduce both markets

The following full study trains the models, evaluates predictions and runs the trading simulation. The final command produces the separate median-spread diagnostic. Use the [checkpoint workflow](docs/guide.md#checkpoint-replay) instead to skip training. Include the execution split and omit `--forecast-only` for portfolio results.

```bash
(
  set -euo pipefail
  for market in csi300 csi500; do
    transalpha download --market "$market"
    transalpha check --market "$market"
    scripts/study.sh --market "$market" --out "runs/study-$market" --device auto \
      --seeds 42 43 44 45 46 --epochs 5 --patience 2 --min-delta 0.00001 \
      --cost-mode closed --cost-bps 10
    scripts/replay_spreads.sh --market "$market" --study "runs/study-$market" \
      --out "runs/study-spreads-$market"
  done
)
```

[Check the results](docs/guide.md#check-the-results) · [Component ablations](docs/ablations.md)

## Step 4 — Forecast Metrics

The [v0.7.0 results](https://github.com/xybarnett/TransAlpha/releases/tag/v0.7.0) cover seeds 42–46 on the same 2024 test panel. IC measures the cross-sectional Pearson correlation between predictions and forward returns at each signal time. Rank IC uses their average ranks. ICIR and Rank ICIR divide the respective time-series means by their sample standard deviations. Each figure reports means and sample standard deviations across seeds. These describe training variability on a shared test period. The [historical audit](legacy/README.md) explains differences from the paper.

TransAlpha attained the highest mean Rank IC in both markets. Its mean Rank IC was **0.0725** on CSI 300 and **0.0644** on CSI 500. Select a figure to enlarge it.

### CSI 300 · Forecast metrics

<a href="plots/readme/csi300/forecasts.png"><picture><source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/forecasts-dark.png"><img src="plots/readme/csi300/forecasts.png" alt="Forecast accuracy and per-seed Rank IC for 14 models on CSI 300" width="860"></picture></a>

### CSI 500 · Forecast metrics

<a href="plots/readme/csi500/forecasts.png"><picture><source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/forecasts-dark.png"><img src="plots/readme/csi500/forecasts.png" alt="Forecast accuracy and per-seed Rank IC for 14 models on CSI 500" width="860"></picture></a>

[Forecast results and definitions](docs/results.md#forecasts)

### Median Spread

At each signal, form two groups of stocks with scores strictly above and strictly below the cross-sectional median, excluding ties. Take the median forward return in the higher group minus the median forward return in the lower group, subtract the historical fixed deduction of 0.001, and average the 16 spreads within each day. We use 241 complete signal days, omitting the isolated first signal. The annualized spread (AR) scales the daily mean by 242.

The forward labels overlap and span 17–32 bars. This diagnostic measures how well scores separate the two groups. It has no position sizes or trade ledger. The fixed deduction is part of the historical statistic. Step 5 uses a separate fee calculation based on executed trades.

The tables report five-seed means. **Bold**, ² and ³ identify the top three values in each column based on unrounded means. Arrows indicate the preferred direction. In these two tables, AR/Vol, Sharpe and drawdown describe the spread series. Turnover here measures changes in group membership. Ties share the best rank.

#### CSI 300 · Median spread

| Model | AR ↑ | AR/Vol ↑ | Sharpe ↑ | MDD ↓ | Turnover ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TransAlpha | **25.15%** | 2.385² | 2.191² | 8.03% | 12.15% |
| TCN | 23.97%² | **2.694** | **2.468** | 6.28%³ | 21.90% |
| Crossformer | 21.81%³ | 2.262³ | 2.051³ | 6.78% | 9.76% |
| Autoformer | 21.29% | 2.222 | 2.012 | 6.92% | 14.03% |
| PatchTST | 20.28% | 2.004 | 1.807 | 7.24% | 8.75% |
| Informer | 19.61% | 2.145 | 1.925 | 6.00%² | 12.83% |
| Pyraformer | 19.26% | 1.903 | 1.699 | 8.61% | 5.41%² |
| RLinear | 19.13% | 2.153 | 1.924 | 6.59% | 23.78% |
| DLinear | 18.54% | 1.912 | 1.702 | 7.44% | 15.60% |
| TiDE | 18.07% | 1.732 | 1.536 | 8.91% | 6.28%³ |
| TimesNet | 17.28% | 1.864 | 1.644 | 8.28% | 6.58% |
| GRU | 15.28% | 1.943 | 1.685 | 7.32% | 12.84% |
| FEDformer | 12.74% | 1.362 | 1.147 | 9.08% | **4.17%** |
| DeepAR | 7.16% | 1.221 | 0.854 | **5.57%** | 17.92% |

#### CSI 500 · Median spread

| Model | AR ↑ | AR/Vol ↑ | Sharpe ↑ | MDD ↓ | Turnover ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TransAlpha | **25.13%** | 2.417³ | 2.224³ | 6.06% | 13.15% |
| Informer | 22.20%² | 2.412 | 2.191 | 5.37% | 14.66% |
| Autoformer | 20.75%³ | 2.536² | 2.290² | 4.98% | 15.57% |
| Crossformer | 20.31% | 2.381 | 2.138 | 5.20% | 10.98% |
| TiDE | 19.92% | 2.357 | 2.116 | 5.04% | 10.90% |
| TCN | 19.08% | **2.700** | **2.410** | 4.12%² | 23.64% |
| TimesNet | 18.79% | 2.166 | 1.931 | 4.84% | 6.11%³ |
| DLinear | 18.67% | 2.039 | 1.818 | 4.98% | 16.58% |
| PatchTST | 18.44% | 2.070 | 1.842 | 5.79% | 10.42% |
| RLinear | 18.24% | 2.411 | 2.141 | **3.79%** | 26.93% |
| Pyraformer | 16.86% | 1.849 | 1.624 | 6.01% | 6.10%² |
| FEDformer | 13.65% | 1.557 | 1.318 | 7.03% | **4.92%** |
| GRU | 12.81% | 1.833 | 1.501 | 4.54% | 14.00% |
| DeepAR | 7.58% | 1.258 | 0.872 | 4.36%³ | 19.34% |

[Spread definitions](docs/guide.md#median-spread-replay) · [Full statistics](docs/results.md#historical-median-spreads)

### From rankings to trading outcomes

TransAlpha ranked first by annualized median spread in both markets. Its simulated net cumulative return ranked seventh on CSI 300 and eighth on CSI 500. The spread and account returns use different horizons and aggregation rules. Gross and net are cumulative CVXPY returns. Turnover is the mean per 15-minute interval.

| Market | Spread AR | Gross cumulative | Net cumulative | Net rank | Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| CSI 300 | 25.15% | 54.35% | −4.70% | 7/14 | 12.49% |
| CSI 500 | 25.13% | 51.79% | −12.03% | 8/14 | 14.12% |

## Step 5 — Portfolio Performance

The public study adds a CVXPY portfolio simulation to the original forecasting analysis. Every 15 trading minutes, the optimizer targets 50% long exposure above the median score and 50% short exposure below it. Each stock is capped at 1% of capital in absolute value. The objective rewards standardized scores and penalizes diagonal risk and squared changes from the previous target weights. Relative variances use up to 64 bars through the signal close. Variances are scaled by the median positive variance with a floor of 0.05. Missing estimates use 1. The risk coefficient is 250 and the target-change penalty is 100.

Each decision updates targets. Only the difference from existing holdings needs to trade. The simulation attempts to fill orders at the next bar’s open. Bars with missing quotes or zero volume cannot fill orders. Unfilled positions carry forward at the latest available mark. The 3,857 forecast timestamps yield 3,856 trading intervals over 241 days. The last signal has no subsequent opening price in the test period. When orders cannot fill, actual holdings can differ from targets. The ledger charges **10 basis points on closed exposure** for reductions, the closing leg of a reversal and executable final liquidations. It assumes fractional trades, intraday resale and access to short positions. These results describe a historical simulation.

Gross and net are cumulative returns. Net AR annualizes the mean daily net return by 242. Net Sharpe uses a 2% annual hurdle. Net MDD includes initial wealth in the running peak. Turnover is the mean of purchases plus sales divided by twice the prior wealth per interval. The tables rank models by mean net cumulative return over five seeds. They use `strategy=optimized` from the [v0.7.0 archives](docs/results.md#files). See [replay precision](docs/guide.md#release-and-replay-precision) for a rounding difference in CSI 300. We omit portfolio IR because the data contain no benchmark returns.

### CSI 300 · CVXPY

| Model | Gross ↑ | Net ↑ | Net AR ↑ | Net Sharpe ↑ | Net MDD ↓ | Turnover ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pyraformer | 34.30% | **5.55%** | **5.58%** | **0.557** | 4.62%² | 6.25%² |
| FEDformer | 26.89% | 3.37%² | 3.48%² | 0.276² | **4.41%** | **5.31%** |
| TiDE | 30.74% | 1.53%³ | 1.51%³ | −0.207 | 6.53% | 6.58%³ |
| Crossformer | 46.68% | 0.85% | 1.02% | −0.145³ | 5.74%³ | 9.72% |
| TimesNet | 32.07% | 0.53% | 0.30% | −0.478 | 7.44% | 7.17% |
| PatchTST | 38.41% | −3.28% | −3.25% | −0.833 | 7.00% | 9.31% |
| TransAlpha | 54.35% | −4.70% | −4.60% | −0.953 | 8.74% | 12.49% |
| Informer | 48.32% | −8.11% | −8.35% | −1.802 | 9.36% | 12.41% |
| GRU | 53.12% | −8.47% | −8.75% | −1.910 | 10.74% | 13.33% |
| Autoformer | 55.64%³ | −10.51% | −11.07% | −2.224 | 12.80% | 14.27% |
| DLinear | 44.32% | −20.23% | −23.02% | −3.825 | 21.24% | 15.48% |
| TCN | **77.85%** | −23.50% | −26.76% | −4.711 | 24.18% | 21.87% |
| DeepAR | 35.17% | −33.06% | −40.36% | −9.958 | 33.20% | 18.24% |
| RLinear | 64.31%² | −34.47% | −42.46% | −6.890 | 34.82% | 23.86% |

### CSI 500 · CVXPY

| Model | Gross ↑ | Net ↑ | Net AR ↑ | Net Sharpe ↑ | Net MDD ↓ | Turnover ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| TimesNet | 40.08% | **6.02%** | **6.00%** | **0.567** | **4.83%** | 7.24%³ |
| Pyraformer | 34.67% | 2.79%² | 2.82%² | 0.066² | 6.15%² | **7.03%** |
| Crossformer | 53.80% | −0.02%³ | 0.17%³ | −0.308³ | 6.96%³ | 11.17% |
| FEDformer | 27.61% | −2.78% | −2.69% | −0.780 | 9.17% | 7.06%² |
| TiDE | 39.24% | −7.50% | −7.64% | −1.576 | 11.27% | 10.58% |
| PatchTST | 42.67% | −8.07% | −8.31% | −1.643 | 11.85% | 11.38% |
| Informer | 64.90% | −8.81% | −9.05% | −1.688 | 12.51% | 15.35% |
| TransAlpha | 51.79% | −12.03% | −12.59% | −1.914 | 15.17% | 14.12% |
| Autoformer | 73.96%³ | −12.85% | −13.67% | −2.479 | 16.01% | 17.80% |
| GRU | 58.42% | −13.62% | −14.93% | −3.461 | 16.65% | 15.78% |
| DLinear | 61.72% | −22.82% | −26.16% | −3.881 | 24.30% | 19.26% |
| TCN | 101.71%² | −24.60% | −28.24% | −4.958 | 25.97% | 25.53% |
| DeepAR | 44.73% | −37.08% | −46.63% | −11.181 | 37.15% | 21.58% |
| RLinear | **102.98%** | −40.99% | −53.32% | −8.420 | 41.19% | 32.09% |

Trading costs reversed TransAlpha's gross gains in both markets. On CSI 500, TimesNet had a smaller gross return than TransAlpha (40.08% versus 51.79%) and lower mean turnover (7.24% versus 14.12%). Its net return was 6.02%. The gross-to-net gap includes the effect of compounding. Turnover counts trades on both sides, while fees apply only to the portion that closes existing positions.

[Optimization problem](docs/guide.md#optimize) · [Portfolio ledger](srcs/backtest.py) · [CVXPY implementation](srcs/optimize.py)

## Step 6 — Prediction Similarity

For each seed, align predictions by ticker and timestamp and compute pairwise Pearson correlations. Average the five correlation matrices. The dendrogram uses average linkage with pairwise distance $1-r$. Select any panel to inspect model labels at full resolution.

### CSI 300 · Prediction similarity

| Prediction correlation | Hierarchical clustering |
| :---: | :---: |
| <a href="plots/readme/csi300/heatmap.png"><picture><source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/heatmap-dark.png"><img src="plots/readme/csi300/heatmap.png" alt="CSI 300 mean prediction correlations" width="398"></picture></a> | <a href="plots/readme/csi300/dendrogram.png"><picture><source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/dendrogram-dark.png"><img src="plots/readme/csi300/dendrogram.png" alt="CSI 300 dendrogram of model predictions" width="398"></picture></a> |

### CSI 500 · Prediction similarity

| Prediction correlation | Hierarchical clustering |
| :---: | :---: |
| <a href="plots/readme/csi500/heatmap.png"><picture><source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/heatmap-dark.png"><img src="plots/readme/csi500/heatmap.png" alt="CSI 500 mean prediction correlations" width="398"></picture></a> | <a href="plots/readme/csi500/dendrogram.png"><picture><source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/dendrogram-dark.png"><img src="plots/readme/csi500/dendrogram.png" alt="CSI 500 dendrogram of model predictions" width="398"></picture></a> |

## Step 7 — Cumulative P&L

Each CVXPY account starts with one unit of wealth. We compound daily net returns separately for each seed and average the five cumulative return paths for each model. The endpoint corresponds to the Net column in Step 5.

### CSI 300 · Net cumulative return

<a href="plots/readme/csi300/pnl_optimized.png"><picture><source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/pnl_optimized-dark.png"><img src="plots/readme/csi300/pnl_optimized.png" alt="Full-period net returns for 14 CVXPY portfolios on CSI 300" width="860"></picture></a>

**Pyraformer** finished highest at **+5.55%**. TransAlpha finished at −4.70%.

### CSI 500 · Net cumulative return

<a href="plots/readme/csi500/pnl_optimized.png"><picture><source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/pnl_optimized-dark.png"><img src="plots/readme/csi500/pnl_optimized.png" alt="Full-period net returns for 14 CVXPY portfolios on CSI 500" width="860"></picture></a>

**TimesNet** finished highest at **+6.02%**. TransAlpha finished at −12.03%.

## Citation

[Proceedings](https://www.ijcai.org/proceedings/2026/580) · [PDF](https://www.ijcai.org/proceedings/2026/0580.pdf) · [DOI](https://doi.org/10.24963/ijcai.2026/580) · [BibTeX](https://www.ijcai.org/proceedings/2026/bibtex/580)

<details>
<summary>BibTeX entry</summary>

```bibtex
@inproceedings{ijcai2026p580,
  title     = {TransAlpha: Lightweight Design Empowers Stock Return Forecasting},
  author    = {Yang, Xiao},
  booktitle = {Proceedings of the Thirty-Fifth International Joint Conference on Artificial Intelligence, {IJCAI-26}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  pages     = {5209--5217},
  year      = {2026},
  doi       = {10.24963/ijcai.2026/580},
  url       = {https://doi.org/10.24963/ijcai.2026/580}
}
```

</details>
