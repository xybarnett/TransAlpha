[TransAlpha](../README.md) / Component ablations · [Main comparisons](results.md) · [Reproduce](guide.md#ablate) · [Trading simulations](portfolios.md#portfolio-ablations)

# Component ablations

Each comparison pairs TransAlpha with one change under the same seeds, training settings and validation rule. The rows stay in a fixed order across markets and measures. Parentheses give the sample SD across seeds.

| Variant | Change |
| --- | --- |
| **w/o TAG** | Bypass temporal attention gating. |
| **w/o CSD** | Bypass cross-sectional denoising. |
| **w/o SP** | Replace Smart Pooling with the temporal mean. The prediction head then receives $d$ features instead of $2d$. |

[Forecasts](#forecasts) · [Historical spreads](#historical-median-spreads)

## Forecasts

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/forecast_ablations-dark.png">
  <img src="../plots/readme/csi300/forecast_ablations.png" width="910" alt="CSI 300 unranked forecast ablations">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/forecast_ablations-dark.png">
  <img src="../plots/readme/csi500/forecast_ablations.png" width="910" alt="CSI 500 unranked forecast ablations">
</picture>

## Historical median spreads

These tables use the [same median split and daily deduction](results.md#historical-median-spreads) as the main comparison. No model or market name enters the calculation.

These tables describe the original median-spread statistic without name adjustments. Both portfolio sections above use [observed prices](data.md#execution-prices).

### CSI 300

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi300/legacy_ablations-dark.png">
  <img src="../plots/readme/csi300/legacy_ablations.png" width="910" alt="CSI 300 unranked historical median spreads for each ablation">
</picture>

### CSI 500

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/csi500/legacy_ablations-dark.png">
  <img src="../plots/readme/csi500/legacy_ablations.png" width="910" alt="CSI 500 unranked historical median spreads for each ablation">
</picture>
