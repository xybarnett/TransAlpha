<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/title-dark.svg">
    <img src="docs/assets/title.svg" width="100%" alt="TransAlpha · Lightweight Design Empowers Stock Return Forecasting">
  </picture>
</h1>

<p align="center">
  <strong>Xiao Yang</strong> · Carleton University · <a href="https://www.ijcai.org/proceedings/2026/580">IJCAI 2026</a> · <a href="https://www.ijcai.org/proceedings/2026/0580.pdf">Paper ↗</a> · <a href="docs/results.md#files">Downloads</a> · <a href="DATA_LICENSE.md">Data terms</a> · <a href="#citation">Cite</a>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="docs/assets/python.svg" height="30" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/get-started/locally/"><img src="docs/assets/pytorch.svg" height="30" alt="PyTorch"></a>
  <a href="https://numpy.org/"><img src="docs/assets/numpy.svg" height="30" alt="NumPy"></a>
  <a href="https://www.cvxpy.org/"><img src="docs/assets/cvxpy.svg" height="30" alt="CVXPY"></a>
  <a href="https://www.h5py.org/"><img src="docs/assets/h5py.svg" height="30" alt="h5py"></a>
  <a href="https://matplotlib.org/"><img src="docs/assets/matplotlib.svg" height="30" alt="Matplotlib"></a>
</p>

Official repository for [TransAlpha, IJCAI 2026](https://www.ijcai.org/proceedings/2026/580). The model ranks stocks using 16 bars of history and 400 factors per stock.

> [!IMPORTANT]
> **Reproducibility** · [v0.8.1](https://github.com/xybarnett/TransAlpha/releases/tag/v0.8.1) reproduces the [revised 2024 study](docs/results.md#reproduction-scope) on CSI 300 and CSI 500 with 14 models, three ablations and five seeds. Corrections to windowing and evaluation change the results relative to the paper. [Historical replay](legacy/README.md) requires private artifacts.
>
> **Return horizon** · The paper describes a 15-minute forward return. The supplied panels record a signal **every 15 minutes**, with [overlapping targets spanning 17–32 trading bars](docs/data.md#return-timing). Portfolio returns use observed execution prices.

[Start](#step-1--quick-start) · [Evaluate](#step-2--evaluate-a-released-checkpoint) · [Train](#step-3--train) · [Forecasts](#step-4--forecast-metrics) · [Ablations](#component-ablations) · [Spreads](#median-spread) · [Similarity](#step-5--prediction-similarity) · [CVXPY](#step-6--cvxpy-portfolios) · [P&L](#step-7--cumulative-pl)

## <img src="docs/assets/start.svg" width="34" height="24" alt="">Step 1 — Quick start

Use Bash and Python 3.10+. For GPU training, replace the CPU install line with the [PyTorch CUDA command](https://pytorch.org/get-started/locally/).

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

**Code and trained checkpoints** use the [MIT License](LICENSE). **CSI 300 and CSI 500 data** are for noncommercial research only. Redistribution of the panels, execution prices or modified copies is prohibited.

Read the [Data Use Agreement](DATA_LICENSE.md). If you agree, fetch and verify the [test panel](docs/data.md#hdf5-layout) with

```bash
transalpha download --market csi300 --split test --accept-data-license
```

Substitute `csi500` for the other market. [Data and checksums](docs/data.md#download-and-verify) · [Project layout](docs/guide.md#project-layout)

## <img src="docs/assets/evaluate.svg" width="34" height="24" alt="">Step 2 — Evaluate a released checkpoint

[Run TransAlpha with seed 42](docs/guide.md#evaluate-one-checkpoint) using just the test panel and a saved checkpoint, or [replay all 85 fits](docs/guide.md#checkpoint-replay) for one market.

## <img src="docs/assets/train.svg" width="34" height="24" alt="">Step 3 — Train

[Train one model](docs/guide.md#fit-one-model) with the released settings or try an [optional grid search](docs/guide.md#tune). The study used fixed profiles, a five-epoch limit and two epochs of patience.

[Architecture](docs/guide.md#forward-pass) · [Five-seed study](docs/guide.md#full-study) · [Verify a run](docs/guide.md#check-the-results) · [Historical audit](legacy/README.md)

## <img src="docs/assets/forecasts.svg" width="34" height="24" alt="">Step 4 — Forecast metrics

TransAlpha had the highest mean **Rank IC** in both markets, **0.0725** on CSI 300 and **0.0644** on CSI 500. Each figure reports means and sample standard deviations across seeds 42–46. The right columns show each seed’s Rank IC. **Bold**, ⋆ and † mark the top three models in ranked columns. [Metric definitions](docs/guide.md#evaluate)

<a href="plots/readme/csi300/forecasts.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/forecasts-dark.png">
  <img src="plots/readme/csi300/forecasts.png" width="860" alt="CSI 300 forecast comparison. TransAlpha led IC and Rank IC. TCN led Rank ICIR.">
</picture></a>

<a href="plots/readme/csi500/forecasts.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/forecasts-dark.png">
  <img src="plots/readme/csi500/forecasts.png" width="860" alt="CSI 500 forecast comparison. TransAlpha led Rank IC with a five-seed mean of 0.0644.">
</picture></a>

### <img src="docs/assets/ablate.svg" width="34" height="24" alt="">Component ablations

Removing **Smart Pooling** produced the largest drop in mean Rank IC in both markets. Removing temporal attention gating increased Rank ICIR in both. [Component definitions and individual seeds](docs/ablations.md) · [Run ablations](docs/guide.md#ablate)

<a href="docs/figures/components.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/components-dark.png">
  <img src="docs/figures/components.png" width="860" alt="Five-seed forecasts for TransAlpha, w/o TAG, w/o CSD and w/o SP. Removing Smart Pooling reduced Rank IC to 0.0663 and 0.0584.">
</picture></a>

### <img src="docs/assets/spread.svg" width="34" height="24" alt="">Median spread

TransAlpha led both markets in annualized median spread, with **25.15% on CSI 300** and **25.13% on CSI 500**. This diagnostic subtracts the lower group’s median forward return from the upper group’s, deducts 10 bp and averages 16 signals per day. The [17–32 bar labels overlap](docs/data.md#return-timing). The spread measures group separation without tracking positions. [Formulas](docs/guide.md#median-spread-replay)

<a href="docs/figures/spreads.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/spreads-dark.png">
  <img src="docs/figures/spreads.png" width="860" alt="Median spreads for all 14 models. The columns in each market are AR, AR/Vol, Sharpe, MDD and group turnover.">
</picture></a>

<a name="step-6--prediction-similarity"></a>

## <img src="docs/assets/similarity.svg" width="34" height="24" alt="">Step 5 — Prediction similarity

The [heatmaps and dendrograms](docs/results.md#prediction-similarity) compare model scores aligned by stock and time. We average the five seed correlation matrices and cluster by average linkage using one minus the correlation.

<details>
<summary>Compare CSI 300 (left) and CSI 500 (right)</summary>

<p align="center">
<a href="plots/readme/csi300/heatmap.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/heatmap-dark.png">
  <img src="plots/readme/csi300/heatmap.png" width="48%" alt="CSI 300 heatmap of pairwise forecast correlations">
</picture></a>
<a href="plots/readme/csi500/heatmap.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/heatmap-dark.png">
  <img src="plots/readme/csi500/heatmap.png" width="48%" alt="CSI 500 heatmap of pairwise forecast correlations">
</picture></a>
</p>

<p align="center">
<a href="plots/readme/csi300/dendrogram.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/dendrogram-dark.png">
  <img src="plots/readme/csi300/dendrogram.png" width="48%" alt="CSI 300 dendrogram from average linkage on one minus correlation">
</picture></a>
<a href="plots/readme/csi500/dendrogram.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/dendrogram-dark.png">
  <img src="plots/readme/csi500/dendrogram.png" width="48%" alt="CSI 500 dendrogram from average linkage on one minus correlation">
</picture></a>
</p>

</details>

<a name="step-5--portfolio-performance"></a>

## <img src="docs/assets/portfolio.svg" width="34" height="24" alt="">Step 6 — CVXPY portfolios

The [CVXPY objective](docs/guide.md#optimize) penalizes the **distance from actual holdings** at each signal close. We use the same L1 coefficient (κ = 1) for every model, market and seed. Every 15 minutes we target 50% long and 50% short, capped at 1% per stock. Trades at the next open incur **10 bp on exposure closed**.

The **exploratory** portfolio study selected κ on the same 2024 observations used for evaluation. Across five seeds, TransAlpha ranked first by mean net cumulative return on CSI 300 (**17.32%**) and third on CSI 500 (**17.60%**). [How the rule was selected](docs/portfolios.md#selection)

Both tables rank **all 14 models** within each market, including DeepAR and RLinear, which lost money on average in both markets. [Portfolio ablations](docs/portfolios.md#portfolio-ablations) · [All 170 runs](docs/cvxpy-seeds.csv) · [Reproduce](docs/guide.md#checkpoint-replay)

<a href="docs/figures/csi300-all.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/csi300-all-dark.png">
  <img src="docs/figures/csi300-all.png" width="860" alt="CSI 300, all 14 models. TransAlpha had the highest mean net return at 17.32% across five seeds.">
</picture></a>

<a href="docs/figures/csi500-all.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/csi500-all-dark.png">
  <img src="docs/figures/csi500-all.png" width="860" alt="CSI 500, all 14 models. TimesNet led with 19.66% net. TransAlpha ranked third with 17.60%.">
</picture></a>

## <img src="docs/assets/pnl.svg" width="34" height="24" alt="">Step 7 — Cumulative P&L

Each chart shows all 14 models. Each line averages five independently compounded net equity paths. The simulation assumes fractional shares, intraday resale and available shorts. [All paths](docs/portfolios.md#all-models) · [Execution and costs](docs/guide.md#portfolio-metrics)

<a href="docs/figures/csi300-pnl-all.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/csi300-pnl-all-dark.png">
  <img src="docs/figures/csi300-pnl-all.png" width="860" alt="CSI 300 cumulative net returns for all 14 models, including DeepAR and RLinear.">
</picture></a>

<a href="docs/figures/csi500-pnl-all.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/csi500-pnl-all-dark.png">
  <img src="docs/figures/csi500-pnl-all.png" width="860" alt="CSI 500 cumulative net returns for all 14 models, with each curve averaged across five seeds.">
</picture></a>

## <img src="docs/assets/cite.svg" width="34" height="24" alt="">Citation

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
