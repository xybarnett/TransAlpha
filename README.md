<div align="center">

# TransAlpha

**Lightweight Design Empowers Stock Return Forecasting**

Xiao Yang · Carleton University · IJCAI 2026 Main Track

[![IJCAI 2026](https://img.shields.io/badge/IJCAI_2026-Paper-17365D?style=flat-square)](https://www.ijcai.org/proceedings/2026/0580.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-246B95?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-C1472C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![MIT](https://img.shields.io/badge/License-MIT-117865?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Data](docs/data.md) · [Experiment guide](docs/guide.md) · [CSI 300](docs/csi300.md) · [CSI 500](docs/csi500.md) · [Citation](#citation)

</div>

TransAlpha ranks stocks every 15 minutes from 400 alpha factors. This repository evaluates the published architecture on two preprocessed A-share panels. [Historical replay](legacy/README.md) is separate from the revised experiments below.

## Quick start

Use Bash and Python 3.10+. For GPU support, replace the CPU installation line with the command from the [PyTorch installer](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/xybarnett/TransAlpha.git
cd TransAlpha
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[plots,portfolio]"

market=csi500  # or csi300
transalpha download --market "$market"
transalpha check --market "$market"
transalpha run --market "$market" --model transalpha --seed 42 --device auto --out runs/first
```

This fits one model for up to five epochs and evaluates its best checkpoint. See [data layout and preprocessing](docs/data.md) for input details. To skip training, [replay released checkpoints](docs/guide.md#checkpoint-replay) using only the test split.

| Market | Processed splits | Checkpoints | Five-seed forecasts |
| --- | ---: | --- | --- |
| [CSI 300](docs/csi300.md) | [7.03 GiB](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) | [85 fits](https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0/csi300-checkpoints.zip) | [Tables and figures](https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0/csi300-forecasts.zip) |
| [CSI 500](docs/csi500.md) | [11.59 GiB](https://github.com/xybarnett/TransAlpha/releases/tag/v0.5.0) | [85 fits](https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0/csi500-checkpoints.zip) | [Tables and figures](https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0/csi500-forecasts.zip) |

## Model and training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/architecture-dark.png">
  <img src="plots/readme/architecture.png" width="830" alt="TransAlpha forward pass showing stock mean and residual, learned time weights, last and maximum pooling, and the output head">
</picture>

*Figure 1.* The factor slices, time weights and hidden activations come from a CSI 300 checkpoint. Denoising operates across stocks. Each stock then gets its own attention weights over 16 bars. The output head combines the last gated state with each channel’s peak. [Equations and implementation notes](docs/guide.md#forward-pass)

## Results

Each market covers **14 models and three ablations across five seeds** (42–46). The table shows TransAlpha test means ± sample SD. We select each checkpoint by validation Rank IC, breaking ties with IC.

| 2024 test | IC ↑ | Rank IC ↑ | ICIR ↑ | Rank ICIR ↑ |
| --- | ---: | ---: | ---: | ---: |
| [CSI 300](docs/csi300.md) | 0.06155 ± 0.00140 | 0.07249 ± 0.00447 | 0.35416 ± 0.03114 | 0.39881 ± 0.02932 |
| [CSI 500](docs/csi500.md) | 0.05840 ± 0.00314 | 0.06439 ± 0.00242 | 0.34826 ± 0.03327 | 0.37426 ± 0.03933 |

Each report shows the top three models per metric, the Rank IC for each seed and paired changes for the ablations.

| Market | Forecasts | Ablations | Prediction similarity | Earlier simulations |
| --- | --- | --- | --- | --- |
| CSI 300 | [14 models](docs/csi300.md#five-seed-forecasts) | [Three components](docs/csi300.md#ablations) | [Heatmap and tree](docs/csi300.md#similarity) | [Portfolios](docs/csi300.md#portfolio-simulations) |
| CSI 500 | [14 models](docs/csi500.md#five-seed-forecasts) | [Three components](docs/csi500.md#ablations) | [Heatmap and tree](docs/csi500.md#similarity) | [Portfolios](docs/csi500.md#portfolio-simulations) |

> [!CAUTION]
> The earlier equal-weight and CVXPY simulations use **three seeds** and assume one-bar returns. The files omit exit times. Overlap could inflate P&L and affect risk estimates. [Return timing](docs/data.md#return-timing)

### Reproduce the five-seed forecasts

```bash
market=csi500  # or csi300
scripts/study.sh --market "$market" --out "runs/forecast-$market" --forecast-only \
  --seeds 42 43 44 45 46 --epochs 5 --patience 2
```

[Extend a three-seed study](docs/guide.md#five-seed-forecasts) · [Replay the earlier simulations](docs/guide.md#full-study)

[Models](models/) · [Pipeline](srcs/) · [Shared defaults](srcs/defaults.json) · [Linux scripts](scripts/) · [Tests](tests/)

**Tutorials**  [Tune](docs/guide.md#tune) · [Train](docs/guide.md#train) · [Evaluate](docs/guide.md#evaluate) · [Ablate](docs/guide.md#ablate) · [Optimize](docs/guide.md#optimize) · [Visualize](docs/guide.md#visualize)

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
