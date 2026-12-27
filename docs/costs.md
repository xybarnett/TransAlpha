[TransAlpha](../README.md) / [CVXPY portfolios](../README.md#step-6--cvxpy-portfolios) · [All models](#all-models) · [Fees](#fee-sensitivity) · [Verification](#verification) · [P&L](../README.md#step-7--cumulative-pl)

# Trading cost experiments

How much of a stock forecast survives trading costs? For TransAlpha in both markets, most fees came from reducing existing positions while staying on the same side. A penalty on changes from actual holdings cut this expense more than a buffer around the median score.

**Scope.** These are exploratory replays of the 2024 test period. The results informed the design, and we had no independent period with both predictions and execution prices for rule selection. The [released simulation](../README.md#released-comparison) remains the main comparison. The [CLI](guide.md#optimize) reproduces the released rule. The experimental variants ran separately.

## What changed

Each rule uses the same saved forecasts and observed prices, five seeds, 15-minute decisions, 50% long and 50% short targets, 1% individual cap and 10 bp per unit of exposure closed. The optimizer sets targets at the signal close. Fills depend on the next bar’s open and volume. Each simulation updates shares and cash after fills, including partial reductions, reversals and final liquidation. See [execution and accounting](guide.md#portfolio-metrics).

- **Control** uses the [original objective](guide.md#optimize), including its squared penalty on changes from the previous target. All six rules use the [corrected rolling risk estimates](guide.md#release-and-replay-precision) and the same numerical solver.
- **L1** subtracts $\frac{\kappa}{2}\lVert w-h\rVert_1$ from the objective. Here $h$ holds actual signed positions marked at the signal close, divided by current equity. We used $\kappa$ of 0.25, 0.50 and 1.00 in score units. This affects the targets. Only executed reductions incur the cash fee.
- **Band** allows new longs above the 55th percentile and new shorts below the 45th. Inside the band, including the boundaries, a held stock stays eligible on its existing side. Flat stocks stay flat. Absolute weights up to $10^{-7}$ count as flat. Ineligible stocks receive zero targets. If either side has fewer than 50 candidates, the rule falls back to the strict median split. The minimum observed was 128, so no fallback was needed.
- **Band + L1** applies the same band with $\kappa=0.50$.

## All models

We replayed **840 paths** across 14 models, two markets, five seeds and six rules. Each cell gives the mean and sample standard deviation of net cumulative return over the five seeds. Rankings compare models within a rule and market. Select a figure for the full-size table.

<a href="figures/csi300-grid.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/csi300-grid-dark.png">
  <img src="figures/csi300-grid.png" width="860" alt="CSI 300 net cumulative returns by model and trading rule. TransAlpha ranked first at L1 1.00 with a mean of 17.32%.">
</picture></a>

<a href="figures/csi500-grid.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/csi500-grid-dark.png">
  <img src="figures/csi500-grid.png" width="860" alt="CSI 500 net cumulative returns by model and trading rule. TransAlpha ranked third at L1 1.00 with a mean of 17.60%.">
</picture></a>

TransAlpha’s gross return at $\kappa=1$ fell by 12.43 percentage points on CSI 300 and 14.21 on CSI 500 relative to the control. All five seeds in each market earned positive net returns at this setting. [Compare all six paths](../README.md#transalpha--exploratory-rules)

## Fee sensitivity

For this check we fixed TransAlpha’s released targets and reran the account at each fee. Trade sizes depend on the account value at each open. We solved for the fee at which **mean terminal equity** over the five seeds equals initial equity.

- **CSI 300** earned +54.35%, +40.15%, +21.27%, +4.94% and −4.70% at 0, 2, 5, 8 and 10 bp. Break-even was **9.00 bp**.
- **CSI 500** earned +51.79%, +36.09%, +15.54%, −1.90% and −12.03% at the same rates. Break-even was **7.65 bp**.

At 10 bp, same-side reductions accounted for **59.10%** and **67.59%** of closed exposure. Changes of side accounted for **40.32%** and **31.81%**. Loss of eligibility, ties and final liquidation made up the balance. The buffer alone reduced switching but increased same-side reductions. Mean net returns stayed negative in both markets.

## Verification

**Released accounts.** For 17 models and variants, two markets and five seeds, we checked all 655,520 allocations against an independent solution of the capped quadratic problem. Maximum absolute differences were 5.47 × 10⁻⁶ in an individual weight, 1.15 × 10⁻⁸ in objective value and 1.68 × 10⁻¹³ in reconstructed equity. The final signal had no later open.

**Exploratory accounts.** A piecewise solution of the optimality conditions uses bisection to enforce each side’s budget. We checked the signed-weight problem independently with [CVXPY](https://www.cvxpy.org/), including its L1 norm, at every TransAlpha decision (231,360) and a stratified sample of 10,047 decisions for the other models. Five solves raised precision warnings and reached optimal status on a fresh solve. Maximum differences were 5.70 × 10⁻⁷ in weight and 2.95 × 10⁻¹⁰ in objective value. The largest constraint violation was 3.96 × 10⁻¹³.

[Portfolio metrics](guide.md#portfolio-metrics) · [Return timing](data.md#return-timing) · [Results and files](results.md#files)
