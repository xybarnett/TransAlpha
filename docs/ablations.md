[TransAlpha](../README.md) / Component ablations · [Main comparisons](results.md) · [Reproduce](guide.md#ablate) · [Trading simulations](portfolios.md#portfolio-ablations)

# Component ablations

Each comparison pairs TransAlpha with one change under the same seeds, training settings and validation rule. The rows stay in a fixed order across markets and measures. In the forecast figures, parentheses give the sample SD across seeds.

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

These tables apply the [main comparison’s original scoring rule](../README.md#portfolio-performance) with all name adjustments disabled. AR/Vol divides the annualized spread by its annualized volatility. Turnover measures group membership changes. Entries give the mean across seeds 42–46. The release figures below include sample SDs. [All formulas](guide.md#median-spread-replay)

### CSI 300

| Variant | AR | AR/Vol | Sharpe | MDD | Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| TransAlpha | 25.15% | 2.385 | 2.191 | 8.03% | 12.15% |
| w/o TAG | 24.91% | 2.412 | 2.216 | 7.68% | 14.61% |
| w/o CSD | 23.09% | 2.175 | 1.987 | 8.27% | 12.14% |
| w/o SP | 19.40% | 1.729 | 1.548 | 10.73% | 3.12% |

### CSI 500

| Variant | AR | AR/Vol | Sharpe | MDD | Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| TransAlpha | 25.13% | 2.417 | 2.224 | 6.06% | 13.15% |
| w/o TAG | 24.48% | 2.585 | 2.370 | 5.09% | 16.36% |
| w/o CSD | 24.75% | 2.409 | 2.213 | 6.06% | 13.49% |
| w/o SP | 21.42% | 1.998 | 1.810 | 7.12% | 3.53% |

<details>
<summary>Full release figures with sample standard deviations</summary>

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

</details>
