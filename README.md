<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/title-dark.svg">
    <img src="docs/assets/title.svg" width="100%" alt="TransAlpha · Lightweight Design Empowers Stock Return Forecasting">
  </picture>
</h1>

<p align="center">
  <strong>Xiao Yang</strong> · Carleton University · <a href="https://www.ijcai.org/proceedings/2026/580">IJCAI 2026</a> · <a href="https://www.ijcai.org/proceedings/2026/0580.pdf">Paper ↗</a> · <a href="docs/results.md#files">Downloads</a> · <a href="#citation">Cite</a>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="docs/assets/python.svg" height="30" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/get-started/locally/"><img src="docs/assets/pytorch.svg" height="30" alt="PyTorch"></a>
  <a href="https://numpy.org/"><img src="docs/assets/numpy.svg" height="30" alt="NumPy"></a>
  <a href="https://www.cvxpy.org/"><img src="docs/assets/cvxpy.svg" height="30" alt="CVXPY"></a>
  <a href="https://www.h5py.org/"><img src="docs/assets/h5py.svg" height="30" alt="h5py"></a>
  <a href="https://matplotlib.org/"><img src="docs/assets/matplotlib.svg" height="30" alt="Matplotlib"></a>
</p>

TransAlpha ranks stocks every 15 trading minutes using 16 bars of history and 400 factors per stock. The [2024 study](docs/results.md) compares **14 models** and **three ablations** on CSI 300 and CSI 500 across five training seeds.

[Start](#step-1--quick-start) · [Evaluate](#step-2--evaluate-a-released-checkpoint) · [Train](#step-3--train) · [Forecasts](#step-4--forecast-metrics) · [Ablations](#component-ablations) · [Spreads](#median-spread) · [Similarity](#step-5--prediction-similarity) · [CVXPY](#step-6--cvxpy-portfolios) · [P&L](#step-7--cumulative-pl)

## Step 1 — Quick start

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

Use `transalpha download --market csi300 --split test` to fetch and verify the [preprocessed test panel](docs/data.md#hdf5-layout). Substitute `csi500` for the other market. [Data and checksums](docs/data.md#download-and-verify) · [Project layout](docs/guide.md#project-layout)

## Step 2 — Evaluate a released checkpoint

[Run TransAlpha with seed 42](docs/guide.md#evaluate-one-checkpoint) using just the test panel and a saved checkpoint, or [replay all 85 fits](docs/guide.md#checkpoint-replay) for one market.

## Step 3 — Train

[Train one model](docs/guide.md#fit-one-model) with the released settings or try an [optional grid search](docs/guide.md#tune). The study used fixed profiles, a five-epoch limit and two epochs of patience.

[Architecture](docs/guide.md#forward-pass) · [Five-seed study](docs/guide.md#full-study) · [Verify a run](docs/guide.md#check-the-results) · [Historical audit](legacy/README.md)

## Step 4 — Forecast metrics

TransAlpha had the highest mean **Rank IC** in both markets, **0.0725** on CSI 300 and **0.0644** on CSI 500. Each figure reports means and sample standard deviations across seeds 42–46. The right columns show each seed’s Rank IC. **Bold**, ⋆ and † mark the top three models in ranked columns. [Metric definitions](docs/guide.md#evaluate)

<a href="plots/readme/csi300/forecasts.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/forecasts-dark.png">
  <img src="plots/readme/csi300/forecasts.png" width="860" alt="CSI 300 forecast comparison. TransAlpha led IC and Rank IC. TCN led Rank ICIR.">
</picture></a>

<a href="plots/readme/csi500/forecasts.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/forecasts-dark.png">
  <img src="plots/readme/csi500/forecasts.png" width="860" alt="CSI 500 forecast comparison. TransAlpha led Rank IC with a five-seed mean of 0.0644.">
</picture></a>

### Component ablations

Removing **Smart Pooling** produced the largest drop in mean Rank IC in both markets. Removing temporal attention gating increased Rank ICIR in both. [Component definitions and individual seeds](docs/ablations.md) · [Run ablations](docs/guide.md#ablate)

<a href="docs/figures/components.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/components-dark.png">
  <img src="docs/figures/components.png" width="860" alt="Five-seed forecasts for TransAlpha, w/o TAG, w/o CSD and w/o SP. Removing Smart Pooling reduced Rank IC to 0.0663 and 0.0584.">
</picture></a>

### Median spread

TransAlpha led both markets in annualized median spread, with **25.15% on CSI 300** and **25.13% on CSI 500**. This diagnostic subtracts the lower group’s median forward return from the upper group’s, deducts 10 bp and averages 16 signals per day. The [17–32 bar labels overlap](docs/data.md#return-timing). The spread measures group separation without tracking positions. [Formulas](docs/guide.md#median-spread-replay)

<a href="docs/figures/spreads.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/spreads-dark.png">
  <img src="docs/figures/spreads.png" width="860" alt="Median spreads for all 14 models. The columns in each market are AR, AR/Vol, Sharpe, MDD and group turnover.">
</picture></a>

<a name="step-6--prediction-similarity"></a>

## Step 5 — Prediction similarity

The [heatmaps and dendrograms](docs/results.md#prediction-similarity) compare model scores aligned by stock and time. We average the five seed correlation matrices and cluster by average linkage using $1-r$.

<details>
<summary>View the heatmap and clustering tree for each market</summary>

<p align="center">
<a href="plots/readme/csi300/heatmap.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/heatmap-dark.png">
  <img src="plots/readme/csi300/heatmap.png" width="394" alt="CSI 300 pairwise correlations between model predictions">
</picture></a>
<a href="plots/readme/csi300/dendrogram.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/dendrogram-dark.png">
  <img src="plots/readme/csi300/dendrogram.png" width="394" alt="CSI 300 clustering by average linkage on one minus correlation">
</picture></a>
</p>

<p align="center">
<a href="plots/readme/csi500/heatmap.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/heatmap-dark.png">
  <img src="plots/readme/csi500/heatmap.png" width="394" alt="CSI 500 pairwise correlations between model predictions">
</picture></a>
<a href="plots/readme/csi500/dendrogram.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/dendrogram-dark.png">
  <img src="plots/readme/csi500/dendrogram.png" width="394" alt="CSI 500 clustering by average linkage on one minus correlation">
</picture></a>
</p>

</details>

<a name="step-5--portfolio-performance"></a>

## Step 6 — CVXPY portfolios

### Released comparison

Every 15 trading minutes, the [optimizer](docs/guide.md#optimize) targets 50% long and 50% short, capped at 1% per stock. Trades execute at the next open when quotes and volume permit. The simulation assumes fractional shares, intraday resale and available shorts. It charges **10 bp on exposure closed**.

In [v0.7.0](https://github.com/xybarnett/TransAlpha/releases/tag/v0.7.0), TransAlpha ranked **7th on CSI 300** and **8th on CSI 500** by net cumulative return. [Accounting rules](docs/guide.md#portfolio-metrics) · [Replay precision](docs/guide.md#release-and-replay-precision)

<a href="docs/figures/csi300-portfolio.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/csi300-portfolio-dark.png">
  <img src="docs/figures/csi300-portfolio.png" width="860" alt="CSI 300 CVXPY simulation. Pyraformer led at +5.55% net. TransAlpha earned +54.35% gross and −4.70% net.">
</picture></a>

<a href="docs/figures/csi500-portfolio.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/csi500-portfolio-dark.png">
  <img src="docs/figures/csi500-portfolio.png" width="860" alt="CSI 500 CVXPY simulation. TimesNet led at +6.02% net. TransAlpha earned +51.79% gross and −12.03% net.">
</picture></a>

### Trading cost experiments

The [six-rule replay](docs/costs.md) kept the same forecasts, 15-minute decisions and 10 bp fee. **L1** penalizes changes from actual holdings. **Band** lets a position keep its direction between the 45th and 55th score percentiles.

At κ = 1, mean turnover per interval fell from 12.49% to **4.93%** on CSI 300 and from 14.12% to **4.05%** on CSI 500. TransAlpha gave up some gross return but earned **+17.32%** and **+17.60%** net. These are exploratory results on the same 2024 test period. We had no independent validation period for selecting κ.

<a href="docs/figures/penalties.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/penalties-dark.png">
  <img src="docs/figures/penalties.png" width="860" alt="TransAlpha on both markets under the control, three L1 penalties, a median buffer, and their combination. The buffer alone left net returns negative.">
</picture></a>

[All 14 models under each rule](docs/costs.md#all-models) · [Fee sensitivity](docs/costs.md#fee-sensitivity) · [Solver checks](docs/costs.md#verification)

## Step 7 — Cumulative P&L

Each line averages five paths after compounding each seed’s daily net returns. The endpoints match the corresponding **Net** figures above. [How P&L is calculated](docs/guide.md#portfolio-metrics)

### TransAlpha · Exploratory rules

<a href="docs/figures/rule-paths.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rule-paths-dark.png">
  <img src="docs/figures/rule-paths.png" width="860" alt="TransAlpha net cumulative returns under all six rules in CSI 300 and CSI 500, January through December 2024.">
</picture></a>

### All models · Released CVXPY portfolios

<a href="plots/readme/csi300/pnl_optimized.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi300/pnl_optimized-dark.png">
  <img src="plots/readme/csi300/pnl_optimized.png" width="860" alt="CSI 300 net cumulative returns for 14 models. Pyraformer finished highest at +5.55%.">
</picture></a>

<a href="plots/readme/csi500/pnl_optimized.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/readme/csi500/pnl_optimized-dark.png">
  <img src="plots/readme/csi500/pnl_optimized.png" width="860" alt="CSI 500 net cumulative returns for 14 models. TimesNet finished highest at +6.02%.">
</picture></a>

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
