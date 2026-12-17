# Selective updates at 1,399,104 parameters

**Primary every8 rule passed 0/4 paired seeds.** Overall decision requires every seed. The fastest single method by median pass time among those within the allowance on every seed was **5**. This secondary ranking needs fresh confirmation.

Each seed shares an initialization and training stream across all arms. Width 96, 4 heads, 12 resident blocks, vocabulary 256. AdamW peak LR 0.003, batch 64, 6,144 updates, checks every 256. All arms use deterministic algorithms and CUDA Graphs on an RTX A6000. Accuracy measures next-byte predictions. The floor is two absolute percentage points below the best fixed endpoint accuracy for the same seed. No BPB filter in the primary rule.

Fixed numbers indicate the active prefix for training and evaluation. The every8 and every4 runs activate all blocks every eighth or fourth update and four otherwise. Freeze trains everything for one eighth of the run and then only the last two blocks, output normalization and output head. All three candidates use all twelve blocks for evaluation. Each checkpoint stores the entire resident state.

| Arm | Median pass s | Updates s | Median BPB | Median accuracy | Worst loss (pp) | Within 2 pp | Beats fastest eligible fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 25.393 | 24.597 | 1.727045 | 67.201% | 2.423 | 1/4 | — |
| 5 | 30.097 | 29.154 | 1.714370 | 67.525% | 1.917 | 4/4 | — |
| 6 | 34.314 | 33.286 | 1.691143 | 67.738% | 1.657 | 4/4 | — |
| 10 | 54.047 | 52.432 | 1.630479 | 68.849% | 0.864 | 4/4 | — |
| 12 | 64.409 | 62.618 | 1.621061 | 69.191% | 0.153 | 4/4 | — |
| freeze | 33.896 | 32.003 | 2.037962 | 61.433% | 8.936 | 0/4 | 0/4 |
| every8 | 31.375 | 29.583 | 1.740744 | 67.096% | 2.515 | 1/4 | 0/4 |
| every4 | 36.469 | 34.482 | 1.730099 | 67.192% | 2.292 | 1/4 | 0/4 |

![Development BPB versus time](small.svg)

## Within-seed verified pass ratios

Divide the reference time by the candidate time, then take the median across seeds. Above one favors the candidate on duration alone. The best comparator is the fastest fixed prefix meeting the accuracy allowance on that seed. No ratio can turn a quality miss into a win. Peak is the median PyTorch allocation before export. Fit includes all checks but excludes final export.

| Arm | vs 6 | vs 10 | vs 12 | vs best | Median fit s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 1.350× | 2.126× | 2.535× | 1.176× | 25.273 | 599.1 |
| 5 | 1.143× | 1.798× | 2.146× | 1.000× | 29.973 | 627.4 |
| 6 | 1.000× | 1.573× | 1.877× | 0.866× | 34.193 | 655.7 |
| 10 | 0.636× | 1.000× | 1.194× | 0.555× | 53.892 | 769.0 |
| 12 | 0.533× | 0.837× | 1.000× | 0.464× | 64.253 | 825.6 |
| freeze | 1.012× | 1.595× | 1.899× | 0.882× | 33.738 | 825.6 |
| every8 | 1.094× | 1.720× | 2.053× | 0.956× | 31.214 | 825.7 |
| every4 | 0.941× | 1.482× | 1.768× | 0.822× | 36.301 | 825.7 |

## Candidate differences versus the fastest qualifying fixed depth

Descriptive 95% Student intervals over four paired seeds. Use the geometric mean for ratios and the arithmetic mean for differences. The comparator may vary by seed. The intervals are unstable at this sample size. They are not adjusted for multiple comparisons and cannot establish equivalence.

| Arm | Verified time ratio | Δ BPB | Δ accuracy (pp) |
|---|---:|---:|---:|
| freeze | 0.8472 [0.7380, 0.9725] | 0.3194 [0.2572, 0.3816] | -6.0661 [-7.3941, -4.7382] |
| every8 | 0.9165 [0.8016, 1.0478] | 0.0221 [-0.0027, 0.0469] | -0.4784 [-0.9417, -0.0150] |
| every4 | 0.7893 [0.6801, 0.9159] | 0.0080 [-0.0151, 0.0310] | -0.2792 [-0.5766, 0.0181] |

### Additional joint checks on the small study

Seeds with at least one observation at or below 1.65 BPB and at or above 67% accuracy. Only the final state is exported. There is no verified time to this target.

4 (0/4), 5 (0/4), 6 (0/4), 10 (4/4), 12 (4/4), freeze (0/4), every8 (0/4), every4 (0/4).

## Secondary curve diagnostic

Time-weighted mean BPB difference from fixed six and ten over pairwise common support. Use the latest recorded score at the start of each interval. Stop at the earlier last check. Positive differences indicate higher BPB for the candidate. A dash means no common interval. The compared clock ranges can differ. The final pass rule above remains primary.

| Seed | Candidate | Δ BPB vs 6 | Δ BPB vs 10 |
|---:|---|---:|---:|
| 171137 | freeze | +0.39618 | +0.20306 |
| 171137 | every8 | +0.03768 | -0.16774 |
| 171137 | every4 | +0.10397 | -0.08136 |
| 373397 | freeze | +0.37731 | +0.21358 |
| 373397 | every8 | +0.03212 | -0.14101 |
| 373397 | every4 | +0.08877 | -0.06507 |
| 571399 | freeze | +0.40004 | +0.21439 |
| 571399 | every8 | +0.01205 | -0.18389 |
| 571399 | every4 | +0.06562 | -0.11217 |
| 771427 | freeze | +0.35626 | +0.16629 |
| 771427 | every8 | +0.06121 | -0.14596 |
| 771427 | every4 | +0.12297 | -0.06287 |

## All outcomes in run order

### Seed 171137

[Log](small-171137.log) · [Job](small-171137.json) · 50,331,648 training targets · 32,768 validation targets · floor 67.067% · fastest eligible fixed 4.

| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| 6 | 33.286 | 34.367 | 34.505 | 1.692946 | 67.752% | 1.315 | True |
| every8 | 29.718 | 31.616 | 31.809 | 1.742216 | 67.139% | 1.929 | True |
| 12 | 63.016 | 64.943 | 65.122 | 1.626709 | 69.067% | 0.000 | True |
| freeze | 32.274 | 34.344 | 34.532 | 2.052922 | 61.176% | 7.892 | False |
| 4 | 24.796 | 25.564 | 25.696 | 1.730566 | 67.429% | 1.639 | True |
| 10 | 53.123 | 54.818 | 54.992 | 1.646916 | 68.634% | 0.433 | True |
| every4 | 35.062 | 37.231 | 37.425 | 1.732513 | 67.361% | 1.706 | True |
| 5 | 29.467 | 30.447 | 30.596 | 1.716953 | 67.590% | 1.477 | True |

### Seed 373397

[Log](small-373397.log) · [Job](small-373397.json) · 50,331,648 training targets · 32,768 validation targets · floor 67.064% · fastest eligible fixed 5.

| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| 5 | 28.654 | 29.349 | 29.460 | 1.710682 | 67.462% | 1.602 | True |
| every4 | 33.880 | 35.371 | 35.514 | 1.738792 | 66.977% | 2.087 | False |
| 10 | 51.706 | 52.964 | 53.102 | 1.624563 | 69.064% | 0.000 | True |
| 4 | 24.397 | 24.982 | 25.090 | 1.761989 | 66.641% | 2.423 | False |
| freeze | 31.731 | 33.132 | 33.260 | 2.023002 | 61.691% | 7.373 | False |
| 12 | 62.220 | 63.485 | 63.613 | 1.629007 | 68.912% | 0.153 | True |
| every8 | 29.424 | 30.710 | 30.846 | 1.755637 | 66.550% | 2.515 | False |
| 6 | 33.264 | 33.970 | 34.070 | 1.689340 | 67.725% | 1.340 | True |

### Seed 571399

[Log](small-571399.log) · [Job](small-571399.json) · 50,331,648 training targets · 32,768 validation targets · floor 67.412% · fastest eligible fixed 5.

| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| every4 | 33.902 | 35.267 | 35.402 | 1.706160 | 67.398% | 2.014 | False |
| 4 | 24.241 | 24.783 | 24.881 | 1.723525 | 67.157% | 2.255 | False |
| 10 | 51.812 | 52.966 | 53.100 | 1.631903 | 68.549% | 0.864 | True |
| 5 | 28.861 | 29.498 | 29.598 | 1.711786 | 67.587% | 1.825 | True |
| freeze | 31.694 | 33.108 | 33.249 | 2.080799 | 60.477% | 8.936 | False |
| 12 | 62.207 | 63.562 | 63.695 | 1.615412 | 69.412% | 0.000 | True |
| 6 | 33.286 | 34.019 | 34.124 | 1.700772 | 67.755% | 1.657 | True |
| every8 | 29.447 | 30.813 | 30.941 | 1.724654 | 67.221% | 2.191 | False |

### Seed 771427

[Log](small-771427.log) · [Job](small-771427.json) · 50,331,648 training targets · 32,768 validation targets · floor 67.315% · fastest eligible fixed 5.

| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| every8 | 29.802 | 31.853 | 32.054 | 1.739272 | 67.053% | 2.261 | False |
| 6 | 33.530 | 34.576 | 34.719 | 1.683795 | 67.688% | 1.627 | True |
| 12 | 63.051 | 65.373 | 65.602 | 1.614570 | 69.315% | 0.000 | True |
| freeze | 32.490 | 34.671 | 34.901 | 1.994276 | 62.268% | 7.047 | False |
| 5 | 29.447 | 30.487 | 30.644 | 1.720297 | 67.398% | 1.917 | True |
| 10 | 53.053 | 54.916 | 55.109 | 1.629054 | 69.107% | 0.208 | True |
| 4 | 24.984 | 25.870 | 26.031 | 1.719850 | 67.245% | 2.069 | False |
| every4 | 35.230 | 37.395 | 37.599 | 1.727686 | 67.023% | 2.292 | False |

Service cost USD 0.298118 before promotions. Within-arm times include setup, fingerprints, capture, switching, development checks and final export with reload and rescoring. Shared startup, data preparation, CPU base creation and disposable warm-up are excluded.

[Frozen protocol](../../selective_protocol.md) · [Training](../../selective_train.py) · [All checks](small.csv)
