[TransAlpha](../README.md) / Portfolios · [Method](guide.md#optimize) · [Reproduce](guide.md#checkpoint-replay) · [Per-seed CSV](cvxpy-seeds.csv) · [Portfolio report](https://github.com/xybarnett/TransAlpha/releases/download/v0.8.0/TransAlpha-portfolios.pdf)

# Trading costs and portfolio returns

We replayed the five saved forecasts per model on the 2024 CSI 300 and CSI 500 execution grids. Each market has 3,856 decisions over 241 trading days. The same CVXPY objective applies to every model and seed. Its **L1 penalty on trading from actual holdings** supplements the squared change from the last target. We kept the 50/50 exposure, 1% stock cap, next-open fills and 10 bp fee on closed exposure.

## Selection

We compared the original objective, L1 coefficients of 0.25, 0.50 and 1.00, a 45th–55th percentile buffer, and the buffer with an L1 coefficient of 0.50. Same-side reductions accounted for 59.10% of TransAlpha’s closed exposure in CSI 300 and 67.59% in CSI 500 under the original rule. The buffer addresses switching sides. The L1 term also discourages same-side trades.

We selected **κ = 1** after examining the [six-rule study](https://github.com/xybarnett/TransAlpha/blob/d402a2a/docs/costs.md). It gave the highest mean net return for TransAlpha in both markets among the rules tested. This is an exploratory comparison on the same test year. We had no unused period with matched forecasts and execution prices to validate the choice.

The [README](../README.md#step-6--cvxpy-portfolios) shows the 12 models with positive five-seed means for cumulative net return, annualized return and Sharpe in **both** markets. This retrospective screen excludes DeepAR and RLinear. It cannot be used to choose a model before trading. The full results below include both, along with all loss-making seeds and drawdowns. The CLI always retains the full set of requested models.

## Verification

We independently reconstructed positions and cash for all 170 accounts. Across 655,520 decisions, the largest per-side objective gap was 1.20 × 10⁻⁸ and the largest difference in net equity was 2.15 × 10⁻¹⁴. For the 140 main model runs, cumulative net returns differed from the earlier piecewise solution by less than 10⁻⁷ per seed. [Verify your run](guide.md#check-the-results)

## All models

Each table reports means and sample standard deviations across seeds 42–46. Bold, ⋆ and † mark the top three unrounded means per column. Each curve averages five paths after daily compounding. The [per-seed file](cvxpy-seeds.csv) stores returns, drawdown and turnover as fractions. [Definitions and assumptions](guide.md#portfolio-metrics)

### CSI 300

<a href="figures/csi300-all.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/csi300-all-dark.png">
  <img src="figures/csi300-all.png" width="860" alt="All 14 CSI 300 models under the L1 trading penalty. TransAlpha ranked first by mean net cumulative return.">
</picture></a>

<a href="figures/csi300-pnl-all.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/csi300-pnl-all-dark.png">
  <img src="figures/csi300-pnl-all.png" width="860" alt="CSI 300 daily net cumulative returns for all 14 models, including DeepAR and RLinear.">
</picture></a>

### CSI 500

<a href="figures/csi500-all.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/csi500-all-dark.png">
  <img src="figures/csi500-all.png" width="860" alt="All 14 CSI 500 models under the L1 penalty. TransAlpha ranked third by mean net cumulative return.">
</picture></a>

<a href="figures/csi500-pnl-all.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/csi500-pnl-all-dark.png">
  <img src="figures/csi500-pnl-all.png" width="860" alt="CSI 500 daily net cumulative returns for all 14 models, including DeepAR and RLinear.">
</picture></a>

## Portfolio ablations

Each ablation changes one component and uses the same trading rule. The rows follow the [forecast comparison](ablations.md) in both markets.

<a href="figures/csi300-ablation.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/csi300-ablation-dark.png">
  <img src="figures/csi300-ablation.png" width="860" alt="TransAlpha and the three component ablations under the L1 rule on CSI 300.">
</picture></a>

<a href="figures/csi500-ablation.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/csi500-ablation-dark.png">
  <img src="figures/csi500-ablation.png" width="860" alt="TransAlpha and the three component ablations under the L1 rule on CSI 500.">
</picture></a>
