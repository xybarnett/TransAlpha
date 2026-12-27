<div align="center">

# TransAlpha

**Lightweight Design Empowers Stock Return Forecasting**

Xiao Yang · Carleton University · IJCAI 2026 Main Track

[![IJCAI 2026](https://img.shields.io/badge/IJCAI_2026-Paper-17365D?style=flat-square)](https://www.ijcai.org/proceedings/2026/0580.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-246B95?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-C1472C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Results](https://img.shields.io/badge/2024%20results-v0.7.0-006C62?style=flat-square)](https://github.com/xybarnett/TransAlpha/releases/tag/v0.7.0)
[![MIT](https://img.shields.io/badge/License-MIT-117865?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Data](docs/data.md) · [Experiments](docs/guide.md) · [Results](docs/results.md) · [Ablations](docs/ablations.md) · [Portfolios](docs/portfolios.md) · [P&L](docs/pnl.md) · [Citation](#citation)

</div>

TransAlpha ranks stocks every 15 minutes using 400 factors and 16 bars of history. The 2024 study covers **CSI 300 and CSI 500**, 14 models, three component ablations and five seeds.

## Quick start

Use Bash and Python 3.10+. For CUDA, use the matching [PyTorch installation command](https://pytorch.org/get-started/locally/) in place of the CPU line.

```bash
git clone https://github.com/xybarnett/TransAlpha.git
cd TransAlpha
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[plots,portfolio]"

market=csi300  # or csi500
transalpha download --market "$market"
transalpha check --market "$market"
run=(--market "$market" --model transalpha --seed 42 --out "runs/first-$market")
transalpha run "${run[@]}" --device auto --epochs 5 --patience 2
```

This downloads the [preprocessed splits and execution prices](docs/data.md), trains one model and evaluates its best checkpoint. See [five-seed reproduction](#reproduce-both-markets) for the main tables. To skip training, [use the released checkpoints](docs/guide.md#checkpoint-replay). To inspect results without Python, [open the main report](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/TransAlpha-2024.pdf).

[Models](models/) · [Python pipeline](srcs/) · [Shared settings](srcs/defaults.json) · [Linux scripts](scripts/) · [Tests](tests/) · [Historical replay](legacy/README.md)

**Tutorials**  [Tune](docs/guide.md#tune) · [Train](docs/guide.md#train) · [Evaluate](docs/guide.md#evaluate) · [Optimize](docs/guide.md#optimize) · [Ablate](docs/guide.md#ablate) · [Visualize](docs/guide.md#visualize)

## Model and training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/architecture-dark.png">
  <img src="plots/readme/architecture.png" width="830" alt="TransAlpha forward pass showing stock mean and residual, learned time weights, last and maximum pooling, and the output head">
</picture>

*Figure 1.* The factor slices, time weights and hidden activations come from a CSI 300 checkpoint. Denoising operates across stocks. Each stock then gets its own attention weights over 16 bars. The output head combines the last gated state with each channel’s peak. [Equations and implementation notes](docs/guide.md#forward-pass)

## Results

### Forecasts

TransAlpha’s test means ± sample SD across seeds 42–46 are shown below. All models use the same validation selection rule. [Compare all 14 models](docs/results.md#forecasts)

| Market | IC ↑ | Rank IC ↑ | ICIR ↑ | Rank ICIR ↑ |
| --- | ---: | ---: | ---: | ---: |
| CSI 300 | 0.06155 ± 0.00140 | 0.07249 ± 0.00447 | 0.35416 ± 0.03114 | 0.39881 ± 0.02932 |
| CSI 500 | 0.05840 ± 0.00314 | 0.06439 ± 0.00242 | 0.34826 ± 0.03327 | 0.37426 ± 0.03933 |

### Historical median spreads

The main comparison uses the original median-split calculation with model and market name adjustments removed. It measures separation between the two groups on overlapping forward labels. Each day averages 16 spreads and includes a fixed 0.1% deduction. **AR/Vol** is the original ratio of annualized spread to volatility.

| Market | AR | AR/Vol | Sharpe | MDD | Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| CSI 300 | 25.15% | 2.385 | 2.191 | 8.03% | 12.15% |
| CSI 500 | 25.13% | 2.417 | 2.224 | 6.06% | 13.15% |

[Main tables](docs/results.md#historical-median-spreads) · [Component ablations](docs/ablations.md) · [Heatmaps and dendrograms](docs/results.md#prediction-similarity) · [Report PDF](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/TransAlpha-2024.pdf)

> [!IMPORTANT]
> Signals arrive every 15 minutes. The [labels span 17–32 bars](docs/data.md#return-timing). A spread ignores position sizes. The [separate trading simulations](docs/portfolios.md) use observed prices and full rebalancing. TransAlpha’s gross returns were positive, but both allocations lost money after fees in both markets. [P&L curves](docs/pnl.md) · [Portfolio supplement](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/TransAlpha-portfolios.pdf)

### Reproduce both markets

```bash
for market in csi300 csi500; do
  transalpha download --market "$market"
  scripts/study.sh --market "$market" --out "runs/forecast-$market" \
    --forecast-only --seeds 42 43 44 45 46 --epochs 5 --patience 2 --device auto
  scripts/replay_spreads.sh --market "$market" --study "runs/forecast-$market" \
    --out "runs/spreads-$market"
done
```

[Checkpoints and data](docs/results.md#files) · [Median-spread method](docs/guide.md#median-spread-replay) · [Reproduce the portfolio supplement](docs/guide.md#full-study) · [Verify results](docs/guide.md#check-the-results)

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
