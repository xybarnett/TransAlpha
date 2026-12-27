<div align="center">

# TransAlpha: Lightweight Design Empowers Stock Return Forecasting

**Xiao Yang** · Carleton University · IJCAI 2026 Main Track

[![Paper](https://img.shields.io/badge/IJCAI_2026-Paper-17365D?style=flat-square)](https://www.ijcai.org/proceedings/2026/580)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-246B95?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Results](https://img.shields.io/badge/2024%20results-v0.7.0-006C62?style=flat-square)](https://github.com/xybarnett/TransAlpha/releases/tag/v0.7.0)
[![MIT license](https://img.shields.io/badge/License-MIT-117865?style=flat-square)](LICENSE)

</div>

Can a lightweight model rank stocks from short histories of high-dimensional factors? TransAlpha uses 16 bars of 400 factors to score stocks every 15 minutes. The public study compares 14 models and three ablations on CSI 300 and CSI 500 in 2024, with five training seeds.

[Quick start](#quick-start) · [Data](#data-and-preprocessing) · [Tuning](#hyperparameter-tuning) · [Training](#training-and-evaluation) · [Forecasts](#forecast-metrics) · [Portfolio metrics](#portfolio-performance) · [Trading supplement](#trading-supplement) · [Citation](#citation)

## Quick start

To inspect results without installing anything, see the [forecast tables](#forecast-metrics) and [portfolio metrics](#portfolio-performance), or open the [main report](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/TransAlpha-2024.pdf).

Use Bash and Python 3.10 or later. For CUDA, substitute the matching [PyTorch installation command](https://pytorch.org/get-started/locally/) for the CPU line. The `plots` extra installs Matplotlib and `portfolio` installs CVXPY and Clarabel.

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

### Evaluate a released checkpoint

Run from the repository root with the environment active. This example evaluates **one model and one seed**. Change `market` to `csi500` for the other panel. The ZIP contains all 85 checkpoints for that market. Only the test split and the selected `best.pt` are used.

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

The CLI finds `checkpoints/<market>/transalpha/seed-42/best.pt` under the output root. It saves `predictions/<market>/transalpha/seed-42/scores.h5` and timestamp correlations in `metrics/<market>/transalpha/seed-42/intervals.csv.gz`. Use a fresh output directory for each experiment. [Train from scratch](#training-and-evaluation) · [Replay all checkpoints](docs/guide.md#checkpoint-replay)

## Data and preprocessing

| Files | CSI 300 | CSI 500 | Purpose |
| --- | --- | --- | --- |
| Preprocessed HDF5 | [v0.2.0](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) | [v0.5.0](https://github.com/xybarnett/TransAlpha/releases/tag/v0.5.0) | Test for replay. Add train and validation for fitting. |
| Model checkpoints | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0/csi300-checkpoints.zip) | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0/csi500-checkpoints.zip) | v0.6.0 validation winners |
| Execution prices | [HDF5](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi300-execution.h5) | [HDF5](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi500-execution.h5) | Add to test data and saved scores for trading |
| Portfolio weights | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi300-weights.zip) | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi500-weights.zip) | Inspect both allocation rules |
| Results | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi300-results.zip) | [ZIP](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/csi500-results.zip) | Inspect metrics, ledgers and figures offline |

Each row holds one ticker at one timestamp. Preprocessing filtered trading status, missing prices and invalid factors, clipped factors to saved percentile bounds, then standardized each cross section. The panel stores both the supplied forward return and its cross-sectional z-score. Eligible stocks vary with coverage and the 16-bar history requirement.

Training spans 4 Jan 2021–28 Sep 2023, validation 9 Oct–29 Dec 2023 and testing 2 Jan–31 Dec 2024. **Signals arrive every 15 minutes. Labels span 17–32 bars.** Adjacent forecasts can share an exit date. Trading simulations use successive observed prices for each rebalance. The raw cross sections are private. Public reproduction starts with the released splits.

[Fields, sample counts and timing](docs/data.md) · [Downloads and checksums](docs/data.md#download-and-verify) · [Project layout](docs/guide.md#project-layout)

## Hyperparameter tuning

Tuning is optional. All 170 released fits used the fixed [profiles](srcs/defaults.json) below. The configurations and training histories record the values used. No trial logs establish a search range or an optimum for these fits.

| Models | Tunable parameters | Released learning rate / weight decay | Search in the study | Checkpoint selection |
| --- | --- | --- | --- | --- |
| DLinear, RLinear, TiDE | LR, decay | 0.001 / 0 | Fixed | Rank IC, then IC |
| GRU, DeepAR, TCN, TimesNet | LR, decay | 0.001 / 0 | Fixed | Rank IC, then IC |
| Informer, Autoformer, PatchTST | LR, decay | 0.001 / 0 | Fixed | Rank IC, then IC |
| Pyraformer, Crossformer, FEDformer | LR, decay | 0.001 / 0 | Fixed | Rank IC, then IC |
| TransAlpha · CSI 300 | LR, decay | 0.001 / 0 | Fixed | Rank IC, then IC |
| TransAlpha · CSI 500 | LR, decay | 0.00003 / 0.000001 | Fixed | Rank IC, then IC |

The [optional grid search](srcs/tune.py) defaults to learning rates (LR) of 0.0001, 0.0003 and 0.001. An empty decay list keeps the profile’s weight decay. Each trial starts from the same seed. The best mean **validation** Rank IC wins, with validation IC breaking ties.

## Training and evaluation

This run uses the released defaults. Choose `auto`, `cpu` or a visible GPU such as `cuda:0`. Set `tune=yes` to try an **illustrative** six-point grid instead. The tuner writes `tuning.json` under the run’s metrics directory. Training reads the winning pair via `--use-tuned`.

```bash
(
  set -euo pipefail
  market=csi300
  model=transalpha
  seed=42
  device=auto
  tune=no
  out="runs/fit-$market-$model-$seed-$tune"
  for split in train val test; do transalpha download --market "$market" --split "$split"; done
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

The verified [TransAlpha profiles](docs/guide.md#released-settings) use hidden widths of **64** for CSI 300 and **128** for CSI 500. Both use 0.5 dropout and Adam, with exponential learning-rate factors of 0.95 and 0.96 respectively. Training stops after two epochs without a Rank IC improvement above 0.00001, up to five epochs. The highest validation score determines `best.pt` even when a small gain does not reset patience.

### TransAlpha architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/architecture-dark.png">
  <img src="plots/readme/architecture.png" width="830" alt="TransAlpha forward pass showing stock mean and residual, learned time weights, last and maximum pooling, and the output head">
</picture>

*Figure 1.* The factor slices, time weights and hidden activations come from a CSI 300 checkpoint. Denoising operates across stocks. Each stock then gets its own attention weights over 16 bars. The output head combines the last gated state with each channel’s peak. [Equations and implementation notes](docs/guide.md#forward-pass)

### Reproduce both markets

Train the fixed profiles and three ablations, then apply the [original scoring rule](docs/guide.md#median-spread-replay). To use the released checkpoints without retraining, follow [checkpoint replay](docs/guide.md#checkpoint-replay) through the final spread calculation.

```bash
for market in csi300 csi500; do
  for split in train val test; do transalpha download --market "$market" --split "$split"; done
  scripts/study.sh --market "$market" --out "runs/forecast-$market" --device auto \
    --forecast-only --seeds 42 43 44 45 46 --epochs 5 --patience 2
  scripts/replay_spreads.sh --market "$market" --study "runs/forecast-$market" \
    --out "runs/spreads-$market"
done
```

The comparison and ablation tables are in `runs/spreads-<market>/main.csv` and `ablations.csv`. The same directory contains per-seed metrics and daily spreads. [Component ablations](docs/ablations.md) · [Heatmaps and dendrograms](docs/results.md#prediction-similarity)

## Forecast metrics

These [v0.7.0 results](https://github.com/xybarnett/TransAlpha/releases/tag/v0.7.0) use five independently trained seeds (42–46) over the same 2024 test period. The [historical audit](legacy/README.md) documents how the public study differs from the archived [IJCAI runs](https://www.ijcai.org/proceedings/2026/580).

At each of 3,857 signal times, IC is the Pearson correlation between scores and forward returns. Rank IC is the correlation of their average ranks. ICIR and Rank ICIR divide each time-series mean by its sample SD. Tables show **mean ± sample SD across seeds** to four decimals. The dispersion measures training variability.

Rows follow descending mean Rank IC here and descending mean AR in the median-spread tables. **Bold**, ² and ³ mark the first three places in each column using unrounded means. Ties share their best rank. ↑ favors larger values and ↓ smaller ones.

### CSI 300 — Forecast Metrics

| Model | IC ↑ | Rank IC ↑ | ICIR ↑ | Rank ICIR ↑ |
| --- | ---: | ---: | ---: | ---: |
| TransAlpha | **0.0615 ± 0.0014** | **0.0725 ± 0.0045** | 0.3542 ± 0.0311³ | 0.3988 ± 0.0293² |
| TCN | 0.0591 ± 0.0022² | 0.0666 ± 0.0027² | 0.3609 ± 0.0258² | **0.4038 ± 0.0135** |
| Crossformer | 0.0529 ± 0.0036 | 0.0659 ± 0.0066³ | 0.3003 ± 0.0200 | 0.3765 ± 0.0180 |
| Pyraformer | 0.0498 ± 0.0018 | 0.0640 ± 0.0058 | 0.2892 ± 0.0342 | 0.3588 ± 0.0182 |
| Autoformer | 0.0535 ± 0.0109 | 0.0635 ± 0.0063 | 0.3391 ± 0.0509 | 0.3780 ± 0.0157 |
| PatchTST | 0.0510 ± 0.0053 | 0.0626 ± 0.0048 | 0.3197 ± 0.0210 | 0.3630 ± 0.0162 |
| RLinear | 0.0494 ± 0.0032 | 0.0623 ± 0.0043 | 0.3059 ± 0.0232 | 0.3671 ± 0.0155 |
| Informer | 0.0511 ± 0.0040 | 0.0623 ± 0.0022 | 0.3248 ± 0.0240 | 0.3898 ± 0.0149³ |
| DLinear | 0.0474 ± 0.0031 | 0.0616 ± 0.0055 | 0.2815 ± 0.0249 | 0.3432 ± 0.0180 |
| TiDE | 0.0482 ± 0.0048 | 0.0616 ± 0.0042 | 0.2810 ± 0.0225 | 0.3590 ± 0.0324 |
| TimesNet | 0.0481 ± 0.0067 | 0.0602 ± 0.0055 | 0.2933 ± 0.0334 | 0.3578 ± 0.0303 |
| GRU | 0.0545 ± 0.0037³ | 0.0574 ± 0.0049 | **0.3705 ± 0.0212** | 0.3843 ± 0.0204 |
| FEDformer | 0.0439 ± 0.0020 | 0.0533 ± 0.0028 | 0.3061 ± 0.0138 | 0.3295 ± 0.0128 |
| DeepAR | 0.0374 ± 0.0038 | 0.0407 ± 0.0043 | 0.3259 ± 0.0259 | 0.3758 ± 0.0105 |

### CSI 500 — Forecast Metrics

| Model | IC ↑ | Rank IC ↑ | ICIR ↑ | Rank ICIR ↑ |
| --- | ---: | ---: | ---: | ---: |
| TransAlpha | 0.0584 ± 0.0031 | **0.0644 ± 0.0024** | 0.3483 ± 0.0333 | 0.3743 ± 0.0393 |
| Informer | 0.0617 ± 0.0026³ | 0.0613 ± 0.0069² | 0.3880 ± 0.0195 | 0.4050 ± 0.0140 |
| Autoformer | 0.0571 ± 0.0079 | 0.0596 ± 0.0059³ | 0.3944 ± 0.0413 | 0.4328 ± 0.0185 |
| Crossformer | 0.0612 ± 0.0039 | 0.0587 ± 0.0078 | 0.3992 ± 0.0307 | 0.4079 ± 0.0267 |
| TCN | **0.0630 ± 0.0045** | 0.0575 ± 0.0067 | 0.4241 ± 0.0282³ | 0.4397 ± 0.0263³ |
| DLinear | 0.0493 ± 0.0039 | 0.0564 ± 0.0058 | 0.3010 ± 0.0122 | 0.3504 ± 0.0279 |
| TiDE | 0.0498 ± 0.0037 | 0.0563 ± 0.0046 | 0.3560 ± 0.0263 | 0.4228 ± 0.0175 |
| TimesNet | 0.0597 ± 0.0059 | 0.0560 ± 0.0062 | 0.3956 ± 0.0378 | 0.3727 ± 0.0314 |
| RLinear | 0.0506 ± 0.0046 | 0.0556 ± 0.0054 | 0.3468 ± 0.0351 | 0.3924 ± 0.0135 |
| PatchTST | 0.0572 ± 0.0036 | 0.0555 ± 0.0057 | 0.3745 ± 0.0207 | 0.3864 ± 0.0131 |
| Pyraformer | 0.0545 ± 0.0048 | 0.0538 ± 0.0067 | 0.3371 ± 0.0323 | 0.3576 ± 0.0289 |
| GRU | 0.0619 ± 0.0054² | 0.0523 ± 0.0078 | **0.4544 ± 0.0494** | 0.4429 ± 0.0540² |
| FEDformer | 0.0510 ± 0.0062 | 0.0512 ± 0.0072 | 0.3464 ± 0.0351 | 0.3643 ± 0.0224 |
| DeepAR | 0.0481 ± 0.0092 | 0.0427 ± 0.0076 | 0.4316 ± 0.0468² | **0.4480 ± 0.0161** |

## Portfolio performance

These tables use the **original median-spread calculation** on the public five-seed forecasts. We disabled the adjustments based on model and market names. For each signal, subtract the median forward return below the median score from the median forward return above it. Average the 16 spreads for each day and deduct a fixed 0.1%. These 241 daily spreads measure group separation on overlapping labels. They ignore portfolio weights.

**AR** is the mean daily spread × 242. **AR/Vol** divides AR by annualized spread volatility. The original script calls this ratio IR and uses no benchmark. **Sharpe** subtracts a 2% annual hurdle from AR before dividing by volatility. **MDD** measures maximum drawdown and **Turnover** measures group membership changes. Each entry is the mean over five seeds.

[Full tables with sample SD](docs/results.md#historical-median-spreads) · [Formulas and source fields](docs/guide.md#median-spread-replay) · [Ablations](docs/ablations.md#historical-median-spreads)

### CSI 300 — Median spreads

| Model | AR ↑ | AR/Vol ↑ | Sharpe ↑ | MDD ↓ | Turnover ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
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

### CSI 500 — Median spreads

| Model | AR ↑ | AR/Vol ↑ | Sharpe ↑ | MDD ↓ | Turnover ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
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

## Trading supplement

The [equal-weight and CVXPY simulations](docs/portfolios.md) track stock positions at observed prices. CVXPY is a later extension. After trading costs, both allocations lost money for TransAlpha in both markets. The [P&L curves](docs/pnl.md#after-fees) show these trading accounts separately from the median spreads above.

[Reproduce both portfolios](docs/guide.md#full-study) · [Verify trading accounts](docs/guide.md#check-the-results) · [Supplement PDF](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/TransAlpha-portfolios.pdf)

<details>
<summary>Observed-price results for both markets · Four trading tables and two P&L figures</summary>

Each rule uses the same scores, targeting 50% long above the median and 50% short below it. Ties have zero target weight. The account rebalances fully at the next bar’s open every 15 trading minutes. It pays **10 bp on exposure closed**, including reductions, the old side of reversals and liquidation at the final close. Positions without a final tradable quote remain at their last mark. Simulations assume fractional trades, intraday resale and available shorts.

The four tables report five-seed means, sorted by net cumulative return. **Bold**, ² and ³ mark the top three values in each column. Gross and net are cumulative returns. Net AR is the mean daily net return × 242. Net Sharpe divides AR less a 2% annual hurdle by annualized sample volatility. Net MDD is the largest decline from a daily peak including initial capital. Turnover averages (purchases + sales) / (2 × prior wealth) per interval. No portfolio benchmark was supplied. [Detailed statistics and ablations](docs/portfolios.md) · [Accounting and limitations](docs/guide.md#portfolio-metrics)

### Equal Weight

Each eligible stock gets an equal share of its side’s allocation.

#### CSI 300 — Equal Weight

| Model | Gross ↑ | Net ↑ | Net AR ↑ | Net Sharpe ↑ | Net MDD ↓ | Turnover ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FEDformer | 19.51% | **0.89%** | **1.01%** | **−0.181** | **5.04%** | **4.39%** |
| Pyraformer | 24.10% | −0.03%² | 0.05%² | −0.406² | 6.00%² | 5.62%² |
| TiDE | 22.20% | −4.70%³ | −4.96%³ | −1.444³ | 9.20%³ | 6.49%³ |
| TimesNet | 23.25% | −4.87% | −5.23% | −1.616 | 9.51% | 6.80% |
| Crossformer | 36.26% | −7.27% | −7.45% | −1.691 | 10.20% | 9.97% |
| PatchTST | 27.36% | −9.80% | −10.27% | −2.168 | 11.55% | 8.96% |
| TransAlpha | 41.60% | −12.10% | −12.80% | −2.612 | 14.19% | 12.36% |
| GRU | 40.01% | −15.36% | −16.67% | −4.088 | 16.47% | 13.05% |
| Informer | 38.96% | −15.96% | −17.33% | −3.732 | 16.71% | 13.03% |
| Autoformer | 42.17%³ | −17.98% | −19.80% | −4.059 | 18.86% | 14.23% |
| DLinear | 32.69% | −27.38% | −32.71% | −6.241 | 27.85% | 15.81% |
| TCN | **56.83%** | −33.10% | −40.30% | −8.344 | 33.31% | 22.10% |
| DeepAR | 26.92% | −36.85% | −46.20% | −13.050 | 36.94% | 18.12% |
| RLinear | 45.55%² | −42.12% | −55.01% | −10.643 | 42.28% | 23.97% |

#### CSI 500 — Equal Weight

| Model | Gross ↑ | Net ↑ | Net AR ↑ | Net Sharpe ↑ | Net MDD ↓ | Turnover ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FEDformer | 18.04% | **−3.24%** | **−3.25%** | **−1.215** | **6.76%** | **5.16%** |
| TimesNet | 22.97% | −3.68%² | −3.75%² | −1.318² | 7.12%² | 6.35%³ |
| Pyraformer | 20.35% | −5.58%³ | −5.85%³ | −1.793³ | 8.92%³ | 6.34%² |
| Crossformer | 36.23% | −11.61% | −12.30% | −3.120 | 13.32% | 11.22% |
| PatchTST | 26.86% | −15.89% | −17.31% | −4.123 | 16.91% | 10.65% |
| TiDE | 27.62% | −17.03% | −18.68% | −4.675 | 18.25% | 11.16% |
| Autoformer | 46.85%³ | −20.21% | −22.63% | −5.323 | 20.93% | 15.80% |
| GRU | 36.27% | −21.11% | −24.01% | −7.395 | 21.95% | 14.23% |
| Informer | 39.76% | −21.32% | −23.97% | −5.458 | 21.99% | 14.89% |
| TransAlpha | 30.61% | −22.07% | −24.95% | −5.002 | 23.10% | 13.39% |
| DLinear | 34.41% | −29.54% | −35.32% | −7.306 | 29.82% | 16.81% |
| TCN | **62.23%** | −35.36% | −43.72% | −11.120 | 35.46% | 23.86% |
| DeepAR | 30.95% | −38.41% | −48.65% | −16.057 | 38.41% | 19.56% |
| RLinear | 54.36%² | −45.66% | −61.54% | −14.159 | 45.70% | 27.15% |

### CVXPY-Optimized Weights

[CVXPY](https://www.cvxpy.org/) allocates each side using standardized scores, diagonal risk from up to 64 past bars and a quadratic penalty on target changes. Risk estimates end at the signal close. The absolute position cap is 1% per stock. [Objective and constraints](docs/guide.md#optimize)

#### CSI 300 — CVXPY-Optimized Weights

| Model | Gross ↑ | Net ↑ | Net AR ↑ | Net Sharpe ↑ | Net MDD ↓ | Turnover ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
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

#### CSI 500 — CVXPY-Optimized Weights

| Model | Gross ↑ | Net ↑ | Net AR ↑ | Net Sharpe ↑ | Net MDD ↓ | Turnover ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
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

### Cumulative portfolio performance

For each model, compound each seed’s net daily returns separately, average the five wealth paths and subtract one. The account starts at the 2 January close and covers 3,856 trading intervals from 3 January through 31 December 2024. [Gross curves and individual models](docs/pnl.md) · [Data and checks](docs/results.md#files)

#### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/cumulative_net-dark.png">
  <img src="plots/readme/csi300/cumulative_net.png" width="960" alt="CSI 300 cumulative net returns for 14 models in 2024, with equal weights above and CVXPY below. FEDformer led Equal Weight at +0.89% and Pyraformer led CVXPY at +5.55%.">
</picture>

FEDformer led Equal Weight at **+0.89%** and Pyraformer led CVXPY at **+5.55%**. [Full size · light](plots/readme/csi300/cumulative_net.png) · [Dark](plots/readme/csi300/cumulative_net-dark.png)

#### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/cumulative_net-dark.png">
  <img src="plots/readme/csi500/cumulative_net.png" width="960" alt="CSI 500 cumulative net returns for 14 models in 2024, with equal weights above and CVXPY below. FEDformer had the smallest Equal Weight loss at −3.24%, while TimesNet led CVXPY at +6.02%.">
</picture>

FEDformer had the smallest Equal Weight loss at **−3.24%**, while TimesNet led CVXPY at **+6.02%**. [Full size · light](plots/readme/csi500/cumulative_net.png) · [Dark](plots/readme/csi500/cumulative_net-dark.png)

</details>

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
  editor    = {Diego Calvanese},
  pages     = {5209--5217},
  year      = {2026},
  month     = {8},
  note      = {Main Track},
  doi       = {10.24963/ijcai.2026/580},
  url       = {https://doi.org/10.24963/ijcai.2026/580}
}
```

</details>
