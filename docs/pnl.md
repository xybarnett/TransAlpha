[TransAlpha](../README.md) / P&L · [Trading cost experiments](costs.md) · [Portfolio statistics](portfolios.md) · [Reproduce](guide.md#visualize) · [Supplement PDF](https://github.com/xybarnett/TransAlpha/releases/download/v0.7.0/TransAlpha-portfolios.pdf)

# Cumulative returns

[Equal weight](#equal-weight) · [CVXPY](#cvxpy) · [After fees](#after-fees)

Each figure compares 14 models. Each seed starts with one unit of capital. We compound each seed’s daily returns and then average the five wealth paths. The endpoints match the corresponding cumulative returns in the [portfolio tables](portfolios.md).

## Equal weight

Before trading costs.

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/pnl_gross_equal-dark.png">
  <img src="../plots/readme/csi300/pnl_gross_equal.png" width="910" alt="CSI 300 equal-weight cumulative gross P&L">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/pnl_gross_equal-dark.png">
  <img src="../plots/readme/csi500/pnl_gross_equal.png" width="910" alt="CSI 500 equal-weight cumulative gross P&L">
</picture>

## CVXPY

Before trading costs.

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/pnl_gross_optimized-dark.png">
  <img src="../plots/readme/csi300/pnl_gross_optimized.png" width="910" alt="CSI 300 CVXPY cumulative gross P&L">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/pnl_gross_optimized-dark.png">
  <img src="../plots/readme/csi500/pnl_gross_optimized.png" width="910" alt="CSI 500 CVXPY cumulative gross P&L">
</picture>

## After fees

Both methods pay 10 bp on closed exposure, including terminal liquidation where quotes are available.

### Equal weight after fees

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/pnl_equal-dark.png">
  <img src="../plots/readme/csi300/pnl_equal.png" width="910" alt="CSI 300 daily cumulative net returns for all models using equal weights">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/pnl_equal-dark.png">
  <img src="../plots/readme/csi500/pnl_equal.png" width="910" alt="CSI 500 daily cumulative net returns for all models using equal weights">
</picture>

### CVXPY after fees

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/pnl_optimized-dark.png">
  <img src="../plots/readme/csi300/pnl_optimized.png" width="910" alt="CSI 300 daily cumulative net returns for all models using CVXPY">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/pnl_optimized-dark.png">
  <img src="../plots/readme/csi500/pnl_optimized.png" width="910" alt="CSI 500 daily cumulative net returns for all models using CVXPY">
</picture>

In the [results ZIP](results.md#inspect-an-archive), open `plots/<market>/seeds-42-43-44-45-46/pnl/<model>.pdf` for both net curves and the range across seeds. The underlying daily series are in `metrics/<market>/seeds-42-43-44-45-46/daily_pnl.csv.gz`. These are hypothetical trading accounts with the [execution assumptions described in the guide](guide.md#portfolio-metrics).
