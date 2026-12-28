[TransAlpha](../README.md) / Results · [Ablations](ablations.md) · [CVXPY and P&L](portfolios.md) · [Main report](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/TransAlpha-2024.pdf)

# 2024 results

[Forecasts](#forecasts) · [Historical spreads](#historical-median-spreads) · [Similarity](#prediction-similarity) · [Files](#files)

Each model’s summary gives the mean and sample SD across five independently trained seeds (42–46). **Bold**, ⋆ and † mark the top three values within each column and market. Ties share their best rank. All fits share the same test period, so dispersion describes training variability.

## Reproduction scope

The [paper](https://www.ijcai.org/proceedings/2026/0580.pdf) studies the full A-share market and four index segments. The public release includes **CSI 300 and CSI 500**. The [checkpoint tutorial](guide.md#checkpoint-replay) regenerates the revised comparisons for 14 models and three TransAlpha ablations, each trained with seeds 42–46. ModernTCN and iTransformer are available for separate runs.

| What changed | How to interpret the release |
| --- | --- |
| Inputs | Windows follow one stock through 16 consecutive exchange slots. Training and validation each exclude the last 32 eligible signals. [Windowing](data.md#windowing) |
| Forecasts | The paper describes a one-bar target. The supplied return runs from the next open to the close of the trading day after entry, spanning 17–32 bars. IC and Rank IC use those overlapping labels. [Timing example](data.md#return-timing) |
| Portfolios | Median spreads describe forecast separation. Equal-weight and CVXPY portfolios use observed prices and next-open trades. We selected the CVXPY penalty on the evaluation year, so these comparisons are exploratory. [Trading assumptions](portfolios.md#selection) |

The revised tables can differ from Tables 2 and 3 of the paper. The [historical audit](../legacy/README.md) documents the original behavior and the private prediction or checkpoint files required to investigate it.

## Forecasts

Each run scores 3,857 cross sections. The left columns summarize prediction quality. The right columns show each seed’s Rank IC. TransAlpha has the highest mean Rank IC on both panels. [Evaluate forecasts](guide.md#evaluate) · [Label timing](data.md#return-timing)

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/forecasts-dark.png">
  <img src="../plots/readme/csi300/forecasts.png" width="910" alt="CSI 300 forecast statistics and each seed’s Rank IC for all 14 models">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/forecasts-dark.png">
  <img src="../plots/readme/csi500/forecasts.png" width="910" alt="CSI 500 forecast statistics and each seed’s Rank IC for all 14 models">
</picture>

## Historical median spreads

The following tables use the five-seed predictions and the original reporting calculation. Each signal contributes the median return of the high-score group minus that of the low-score group. We average 16 spreads per signal day and deduct 0.1%. These labels overlap. The statistics describe separation between groups and ignore stock weights. See the [replay command](guide.md#median-spread-replay) and the [separate accounts using observed prices](portfolios.md).

The [main tables](../README.md#median-spread) use the same headings as these release figures. AR/Vol divides AR by annualized spread volatility. This is the historical script’s IR formula and uses no benchmark. Turnover counts changes in group membership. For TransAlpha the daily averages before the deduction were 20.39 bp on each market, rounded to two decimal places. After the 10 bp deduction the remaining spread was about 10.39 bp. We multiply the daily mean by 242 and compute ratios separately per seed. [Historical replay](../legacy/README.md) also supports the private archive.

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/legacy_main-dark.png">
  <img src="../plots/readme/csi300/legacy_main.png" width="910" alt="CSI 300 historical median-spread statistics across five seeds">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/legacy_main-dark.png">
  <img src="../plots/readme/csi500/legacy_main.png" width="910" alt="CSI 500 historical median-spread statistics across five seeds">
</picture>

## Prediction similarity

CSI 300 is on the left and CSI 500 on the right. Select a plot to see its full size. Each heatmap averages five seed-specific Pearson correlation matrices after aligning predictions by stock and timestamp. The dendrogram below it uses average linkage on one minus the correlation. [Regenerate the figures](guide.md#visualize)

<p align="center">
<a href="../plots/readme/csi300/heatmap.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/heatmap-dark.png">
  <img src="../plots/readme/csi300/heatmap.png" width="48%" alt="CSI 300 heatmap of pairwise forecast correlations">
</picture></a>
<a href="../plots/readme/csi500/heatmap.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/heatmap-dark.png">
  <img src="../plots/readme/csi500/heatmap.png" width="48%" alt="CSI 500 heatmap of pairwise forecast correlations">
</picture></a>
</p>

<p align="center">
<a href="../plots/readme/csi300/dendrogram.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/dendrogram-dark.png">
  <img src="../plots/readme/csi300/dendrogram.png" width="48%" alt="CSI 300 dendrogram from average linkage on one minus correlation">
</picture></a>
<a href="../plots/readme/csi500/dendrogram.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/dendrogram-dark.png">
  <img src="../plots/readme/csi500/dendrogram.png" width="48%" alt="CSI 500 dendrogram from average linkage on one minus correlation">
</picture></a>
</p>

## Files

[Current CVXPY results for all 170 runs](cvxpy-seeds.csv) · [Recompute the L1 targets](guide.md#checkpoint-replay)

The [v0.8.1 release](https://github.com/xybarnett/TransAlpha/releases/tag/v0.8.1) includes both markets, five seeds, and the current L1 portfolio rule. Download the [forecast and spread report](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/TransAlpha-2024.pdf) or the [CVXPY report](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/TransAlpha-portfolios.pdf) to inspect the full comparisons.

**Before downloading** · The [Data Use Agreement](../DATA_LICENSE.md) permits noncommercial research and prohibits redistribution of the splits and execution grids, including modified copies. Both checkpoint ZIPs use the [MIT License](../LICENSE). Include its copyright and permission notice when redistributing the models.

| Market | Preprocessed splits | Validation winners | Execution grid | Results | Target weights |
| --- | --- | --- | --- | --- | --- |
| CSI 300 | [7.03 GiB](https://github.com/xybarnett/TransAlpha/releases/tag/v0.8.1) | [85 checkpoints](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/csi300-checkpoints.zip) | [HDF5](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/csi300-execution.h5) | [Metrics and figures](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/csi300-results.zip) | [HDF5 archive](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/csi300-weights.zip) |
| CSI 500 | [11.59 GiB](https://github.com/xybarnett/TransAlpha/releases/tag/v0.8.1) | [85 checkpoints](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/csi500-checkpoints.zip) | [HDF5](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/csi500-execution.h5) | [Metrics and figures](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/csi500-results.zip) | [HDF5 archive](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/csi500-weights.zip) |

[SHA-256 checksums](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1/SHA256SUMS) · [Reproduce the full study](guide.md#full-study)


### Inspect an archive

```bash
(
  set -euo pipefail
  market=csi300  # or csi500
  url=https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1
  mkdir -p runs
  mkdir "runs/released-$market"
  cd "runs/released-$market"
  curl -fsSLO "$url/SHA256SUMS"
  files=("$market-results.zip")
  # files+=("$market-weights.zip")  # optional stock-level weights
  for file in "${files[@]}"; do
    curl -fsSLO "$url/$file"
    awk -v f="$file" '$2 == f' SHA256SUMS | sha256sum -c -
    python -m zipfile -e "$file" .
  done
)
```

Under `runs/released-<market>/`, open `historical/<market>/main.csv` and `historical/<market>/ablations.csv` for the primary comparison. The same folder contains individual seeds and daily spreads. In `metrics/<market>/seeds-42-43-44-45-46/`, `forecasts.csv` summarizes forecasts and `risk.csv` separates the before-fee and after-fee portfolios. The `checks/` folder contains the per-run verification results. Extract the optional weights ZIP under the same root to inspect the [target matrices](guide.md#inspect-targets).
