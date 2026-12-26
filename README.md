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

| Market | Processed splits | Checkpoints | Results and figures | Stock weights |
| --- | ---: | --- | --- | --- |
| [CSI 300](docs/csi300.md) | [7.03 GiB](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) | [51 fits](https://github.com/xybarnett/TransAlpha/releases/download/v0.4.0/csi300-checkpoints.zip) | [Download](https://github.com/xybarnett/TransAlpha/releases/download/v0.5.0/csi300-results.zip) | [HDF5](https://github.com/xybarnett/TransAlpha/releases/download/v0.4.0/csi300-weights.zip) |
| [CSI 500](docs/csi500.md) | [11.59 GiB](https://github.com/xybarnett/TransAlpha/releases/tag/v0.5.0) | [51 fits](https://github.com/xybarnett/TransAlpha/releases/download/v0.5.0/csi500-checkpoints.zip) | [Download](https://github.com/xybarnett/TransAlpha/releases/download/v0.5.0/csi500-results.zip) | [HDF5](https://github.com/xybarnett/TransAlpha/releases/download/v0.5.0/csi500-weights.zip) |

## Model and training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/architecture-dark.png">
  <img src="plots/readme/architecture.png" width="830" alt="TransAlpha forward pass showing stock mean and residual, learned time weights, last and maximum pooling, and the output head">
</picture>

*Figure 1.* The factor slices, time weights and hidden activations come from a CSI 300 checkpoint. Denoising operates across stocks. Each stock then gets its own attention weights over 16 bars. The output head combines the last gated state with each channel’s peak. [Equations and implementation notes](docs/guide.md#forward-pass)

## Results

The revised benchmark covers 14 models and three ablations per market. The table shows **TransAlpha test means ± sample SD** across seeds 42, 43 and 44. We select the checkpoint by validation Rank IC, breaking ties with IC.

| 2024 test | IC ↑ | Rank IC ↑ | ICIR ↑ | Rank ICIR ↑ |
| --- | ---: | ---: | ---: | ---: |
| [CSI 300](docs/csi300.md) | 0.06070 ± 0.00102 | 0.07157 ± 0.00593 | 0.36206 ± 0.03731 | 0.41505 ± 0.02611 |
| [CSI 500](docs/csi500.md) | 0.05865 ± 0.00302 | 0.06310 ± 0.00214 | 0.35496 ± 0.02725 | 0.38434 ± 0.04722 |

Compare **all models** within one portfolio rule. Each report ranks the top three results per metric, ranks ablations separately and compares all 14 cumulative P&L curves on one axis.

| Market | Equal weight | CVXPY | Prediction similarity |
| --- | --- | --- | --- |
| CSI 300 | [Tables and P&L](docs/csi300.md#equal-weight) | [Tables and P&L](docs/csi300.md#cvxpy) | [Heatmap and tree](docs/csi300.md#similarity) |
| CSI 500 | [Tables and P&L](docs/csi500.md#equal-weight) | [Tables and P&L](docs/csi500.md#cvxpy) | [Heatmap and tree](docs/csi500.md#similarity) |

> [!CAUTION]
> The simulations assume each return covers one 15-minute bar. Adjacent same-stock returns correlate at about 0.95 in both panels. Exit times are unavailable. Overlap could inflate compounded P&L and affect risk estimates. [Data diagnostics](docs/data.md#return-timing)

### Reproduce a full market

```bash
market=csi500  # or csi300
scripts/study.sh --market "$market" --out "runs/$market" --seeds 42 43 44 \
  --epochs 5 --patience 2 --horizon-bars 1 --cost-mode closed --cost-bps 10
```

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
