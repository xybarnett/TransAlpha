[TransAlpha](../README.md) / Portfolios · [Main results](results.md) · [Trading cost experiments](costs.md) · [Component ablations](ablations.md) · [P&L](pnl.md) · [Supplement PDF](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/TransAlpha-portfolios.pdf)

# Observed-price portfolios

[Equal weight](#equal-weight) · [CVXPY](#cvxpy) · [After fees](#after-fees) · [Ablations](#portfolio-ablations) · [Reproduce](guide.md#full-study)

This supplement tracks stock holdings separately from the [median-spread calculation](results.md#historical-median-spreads). The two portfolios use the same 3,856 intervals over 241 trading days. Each targets 50% long and 50% short at the next open. Each table gives means and sample SDs for seeds 42–46. **Bold**, ⋆ and † mark the top three column values in each main comparison.

AR annualizes the arithmetic mean of daily returns. Geometric AR annualizes compounded wealth. AR/Vol divides AR by annual volatility. Sharpe uses the original 2% annual hurdle. MDD measures the largest decline from a prior daily peak. No reference return series was supplied for portfolio IR. [Metric definitions](guide.md#portfolio-metrics)

## Equal weight

At each signal, assign half the capital equally to scores above the median and short half equally below. Mark old positions through the next open and rebalance the full account. Ties receive zero target weight. [Execution and costs](guide.md#portfolio-metrics) The following figures exclude fees.

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/gross_equal-dark.png">
  <img src="../plots/readme/csi300/gross_equal.png" width="910" alt="CSI 300 equal weight before transaction costs">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/gross_equal-dark.png">
  <img src="../plots/readme/csi500/gross_equal.png" width="910" alt="CSI 500 equal weight before transaction costs">
</picture>

## CVXPY

The optimizer redistributes capital within each side using standardized forecasts, trailing risk and a penalty on changes in target weights. The following figures exclude fees. [Optimization problem](guide.md#optimize)

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/gross_optimized-dark.png">
  <img src="../plots/readme/csi300/gross_optimized.png" width="910" alt="CSI 300 CVXPY before transaction costs">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/gross_optimized-dark.png">
  <img src="../plots/readme/csi500/gross_optimized.png" width="910" alt="CSI 500 CVXPY before transaction costs">
</picture>

## After fees

Both rules pay **0.1% of exposure closed**, including reductions, reversals and final exits. The gross and net columns show cumulative returns. AR, volatility, AR/Vol, Sharpe and drawdown use the **net** account. Turnover measures traded value per rebalance. Fees exceeded TransAlpha’s trading gains for both allocations in both markets.

### Equal weight after fees

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/results-dark.png">
  <img src="../plots/readme/csi300/results.png" width="910" alt="CSI 300 equal-weight returns, risk and turnover after simulated execution">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/results-dark.png">
  <img src="../plots/readme/csi500/results.png" width="910" alt="CSI 500 equal-weight returns, risk and turnover after simulated execution">
</picture>

### CVXPY after fees

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/results_optimized-dark.png">
  <img src="../plots/readme/csi300/results_optimized.png" width="910" alt="CSI 300 CVXPY returns, risk and turnover after simulated execution">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/results_optimized-dark.png">
  <img src="../plots/readme/csi500/results_optimized.png" width="910" alt="CSI 500 CVXPY returns, risk and turnover after simulated execution">
</picture>

One CSI 300 stock lacked a final quote. The last observed mark left mean gross exposure of 0.33% for equal weights and 0.60% for CVXPY on TransAlpha. Both methods assume fractional trades, intraday resale and available shorts. [Limitations](guide.md#portfolio-metrics)

## Portfolio ablations

Each block compares identical seeds for the full model and three variants. See the [component definitions](ablations.md). Removing Smart Pooling reduced turnover and improved net P&L in these runs while lowering mean Rank IC in both markets.

### Equal weight before fees

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/gross_equal_ablations-dark.png">
  <img src="../plots/readme/csi300/gross_equal_ablations.png" width="910" alt="CSI 300 equal-weight ablations before fees">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/gross_equal_ablations-dark.png">
  <img src="../plots/readme/csi500/gross_equal_ablations.png" width="910" alt="CSI 500 equal-weight ablations before fees">
</picture>

### CVXPY before fees

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/gross_optimized_ablations-dark.png">
  <img src="../plots/readme/csi300/gross_optimized_ablations.png" width="910" alt="CSI 300 CVXPY ablations before fees">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/gross_optimized_ablations-dark.png">
  <img src="../plots/readme/csi500/gross_optimized_ablations.png" width="910" alt="CSI 500 CVXPY ablations before fees">
</picture>

### Equal weight after fees

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/ablations-dark.png">
  <img src="../plots/readme/csi300/ablations.png" width="910" alt="CSI 300 unranked equal-weight ablations">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/ablations-dark.png">
  <img src="../plots/readme/csi500/ablations.png" width="910" alt="CSI 500 unranked equal-weight ablations">
</picture>

### CVXPY after fees

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/ablations_optimized-dark.png">
  <img src="../plots/readme/csi300/ablations_optimized.png" width="910" alt="CSI 300 unranked CVXPY ablations">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/ablations_optimized-dark.png">
  <img src="../plots/readme/csi500/ablations_optimized.png" width="910" alt="CSI 500 unranked CVXPY ablations">
</picture>
