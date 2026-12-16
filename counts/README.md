# Count initialization on C and C++ source code

Eight paired seeds on an Apple M1, four per split. All 16 runs use the same six-block, 1,268,736-parameter Transformer. See the [study plan](../count_protocol.md), [environment and input hashes](manifest.json), [individual logs](runs/) and [statistical controls](controls.json).

![Training time and test loss for both splits](comparison.svg)

## Time and held-out quality

For each seed we charge the new method all four epochs, including the statistics pass and weight construction. For the random baseline we use its first epoch within 0.03 bits per byte (BPB) of its own best validation loss. The ratio is baseline time to target divided by total candidate time. Values above 1 favor count initialization.

| Split | Strict wins | Median paired ratio | Baseline to target | Count total | Of which initialization | Baseline total |
|---|---:|---:|---:|---:|---:|---:|
| A | 4/4 | 2.40× | 38.84 s | 17.43 s | 214 ms | 51.70 s |
| B | 4/4 | 1.49× | 29.48 s | 17.84 s | 270 ms | 45.86 s |

Times are medians. Ratios are computed within pairs before taking the median. A strict win requires a lower time, final validation BPB at or below the best baseline BPB, and no regression in either final test BPB or accuracy. The 0.03 allowance only gives the baseline an earlier stop. All quality checks use zero tolerance.

## What did the gradient updates add?

The table uses smoothed training counts directly. The initial network encodes those probabilities approximately, before any optimizer updates. The final two rows per split are averages over four trained checkpoints. Lower BPB and higher next-byte accuracy are better.

| Split | Predictor | Test BPB | Test accuracy |
|---|---|---:|---:|
| A | Count table only | 3.2803 | 44.84% |
| A | Initialized network, 0 updates | 3.2880 | 44.49% |
| A | Random start, 96 updates | 3.8733 | 32.88% |
| A | Count start, 32 updates | 3.2807 | 46.41% |
| B | Count table only | 3.3701 | 40.84% |
| B | Initialized network, 0 updates | 3.3785 | 40.97% |
| B | Random start, 96 updates | 3.9301 | 31.51% |
| B | Count start, 32 updates | 3.4430 | 42.78% |

## Individual pairs

Each quality cell lists the full baseline first and count initialization second. The baseline uses its best validation score and its final test score. The count method uses the final checkpoint for both.

| Seed | Baseline to target | Count total | Ratio | Validation BPB | Test BPB | Test accuracy | Result |
|---:|---:|---:|---:|---:|---:|---:|---|
| 671 | 45.90 s (epoch 10) | 18.16 s | 2.53× | 3.7295 / 3.0887 | 3.8917 / 3.2952 | 32.67% / 46.27% | Pass |
| 672 | 39.62 s (epoch 9) | 16.92 s | 2.34× | 3.7462 / 3.0693 | 3.8765 / 3.2642 | 32.95% / 46.39% | Pass |
| 673 | 37.95 s (epoch 9) | 17.94 s | 2.12× | 3.7008 / 3.0866 | 3.8490 / 3.2797 | 32.98% / 46.47% | Pass |
| 674 | 38.06 s (epoch 9) | 15.53 s | 2.45× | 3.7167 / 3.0747 | 3.8758 / 3.2839 | 32.90% / 46.52% | Pass |
| 681 | 29.49 s (epoch 7) | 21.23 s | 1.39× | 4.1703 / 3.8561 | 3.9274 / 3.4468 | 31.40% / 42.45% | Pass |
| 682 | 29.47 s (epoch 7) | 18.51 s | 1.59× | 4.1526 / 3.8533 | 3.9121 / 3.4429 | 31.65% / 42.83% | Pass |
| 683 | 23.89 s (epoch 8) | 17.17 s | 1.39× | 4.1796 / 3.8564 | 3.9353 / 3.4443 | 31.52% / 42.81% | Pass |
| 684 | 33.31 s (epoch 9) | 17.12 s | 1.94× | 4.1789 / 3.8590 | 3.9456 / 3.4382 | 31.47% / 43.02% | Pass |

## Separate timing check

After the main experiment, we repeated the last seed from each split in reverse treatment order without simultaneous local CPU tests. These are repeat measurements of the same examples and seeds. They do not enter the main medians. See the [repeat logs](repeat/runs/).

| Seed | Baseline to target | Count total | Ratio | Test BPB (full / count) | Strict win |
|---:|---:|---:|---:|---:|---|
| 674 | 15.71 s | 7.47 s | 2.10× | 3.8758 / 3.2839 | Yes |
| 684 | 16.39 s | 7.34 s | 2.23× | 3.9456 / 3.4382 | Yes |

## Scope

These are end-to-end training recipe comparisons. The candidate uses a lower peak learning rate and 32 updates instead of 96. We do not infer a per-step speedup. The same two small splits were used during development. Seeds vary initialization and order, not the projects or training files. Timing depends on device load. Raw logs include all runs, and the checkpoint check reloads every model before comparing test scores.

Rebuild from the repository root with `python3 count_report.py counts`. Add `--json` for machine-readable output or `--svg` to regenerate the chart.
