# Selective updates at 297,344,256 parameters

**Primary every8 rule passed 0/4 paired seeds.** Overall decision requires every seed. The fastest single method by median pass time among those within the allowance on every seed was **4**. This secondary ranking needs fresh confirmation.

Each seed shares an initialization and training stream across all arms. Width 1408, 11 heads, 12 resident blocks, vocabulary 4,096. AdamW peak LR 0.0003, batch 8, 1,024 updates, checks every 128. All arms use deterministic algorithms and CUDA Graphs on an RTX A6000. Accuracy measures next-token predictions. The floor is two absolute percentage points below the best fixed endpoint accuracy for the same seed. No BPB filter in the primary rule.

Fixed numbers indicate the active prefix for training and evaluation. The every8 and every4 runs activate all blocks every eighth or fourth update and four otherwise. Freeze trains everything for one eighth of the run and then only the last two blocks, output normalization and output head. All three candidates use all twelve blocks for evaluation. Each checkpoint stores the entire resident state.

| Arm | Median pass s | Updates s | Median BPB | Median accuracy | Worst loss (pp) | Within 2 pp | Beats fastest eligible fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 38.567 | 22.801 | 2.553970 | 38.045% | 0.000 | 4/4 | — |
| 5 | 45.404 | 28.015 | 2.570672 | 37.731% | 0.482 | 4/4 | — |
| 6 | 50.257 | 33.116 | 2.584210 | 37.251% | 1.142 | 4/4 | — |
| 10 | 72.475 | 54.323 | 2.615959 | 36.819% | 1.447 | 4/4 | — |
| 12 | 83.414 | 64.765 | 2.630270 | 36.459% | 1.684 | 4/4 | — |
| freeze | 46.856 | 28.287 | 3.151449 | 25.057% | 13.427 | 0/4 | 0/4 |
| every8 | 46.817 | 28.202 | 2.600619 | 37.362% | 1.183 | 4/4 | 0/4 |
| every4 | 52.606 | 33.386 | 2.591502 | 37.258% | 0.942 | 4/4 | 0/4 |

![Development BPB versus time](tokens.svg)

## Within-seed verified pass ratios

Divide the reference time by the candidate time, then take the median across seeds. Above one favors the candidate on duration alone. The best comparator is the fastest fixed prefix meeting the accuracy allowance on that seed. No ratio can turn a quality miss into a win. Peak is the median PyTorch allocation before export. Fit includes all checks but excludes final export.

| Arm | vs 6 | vs 10 | vs 12 | vs best | Median fit s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 1.291× | 1.873× | 2.162× | 1.000× | 28.724 | 2674.9 |
| 5 | 1.115× | 1.591× | 1.837× | 0.856× | 34.513 | 2992.7 |
| 6 | 1.000× | 1.442× | 1.661× | 0.775× | 39.977 | 3310.4 |
| 10 | 0.693× | 1.000× | 1.154× | 0.534× | 62.158 | 4581.6 |
| 12 | 0.602× | 0.867× | 1.000× | 0.463× | 73.169 | 5217.2 |
| freeze | 1.067× | 1.537× | 1.779× | 0.815× | 36.681 | 5217.2 |
| every8 | 1.058× | 1.543× | 1.781× | 0.822× | 36.601 | 5217.2 |
| every4 | 0.967× | 1.380× | 1.596× | 0.738× | 42.041 | 5217.2 |

## Candidate differences versus the fastest qualifying fixed depth

Descriptive 95% Student intervals over four paired seeds. Use the geometric mean for ratios and the arithmetic mean for differences. The comparator may vary by seed. The intervals are unstable at this sample size. They are not adjusted for multiple comparisons and cannot establish equivalence.

| Arm | Verified time ratio | Δ BPB | Δ accuracy (pp) |
|---|---:|---:|---:|
| freeze | 0.8157 [0.7882, 0.8442] | 0.5940 [0.5806, 0.6075] | -12.9254 [-13.5361, -12.3147] |
| every8 | 0.8130 [0.7787, 0.8488] | 0.0339 [0.0089, 0.0590] | -0.7439 [-1.2670, -0.2209] |
| every4 | 0.7412 [0.7234, 0.7593] | 0.0308 [0.0148, 0.0467] | -0.7189 [-1.0955, -0.3423] |

### Exposure

Training uses only 8,192 lexical windows per arm. Positions after the last valid prediction are padded and ignored by scoring. Token accuracy depends on the vocabulary. The larger model is at an early stage of learning. No token, BPB or timing ratio is comparable across the two studies without accounting for the changed task, shape, LR and budget. [Tokenization](../../selective_tokens.md)

## Secondary curve diagnostic

Time-weighted mean BPB difference from fixed six and ten over pairwise common support. Use the latest recorded score at the start of each interval. Stop at the earlier last check. Positive differences indicate higher BPB for the candidate. A dash means no common interval. The compared clock ranges can differ. The final pass rule above remains primary.

| Seed | Candidate | Δ BPB vs 6 | Δ BPB vs 10 |
|---:|---|---:|---:|
| 171137 | freeze | +0.35152 | +0.08624 |
| 171137 | every8 | -0.05694 | -0.30619 |
| 171137 | every4 | +0.02461 | -0.22710 |
| 373397 | freeze | +0.37497 | +0.06851 |
| 373397 | every8 | -0.03417 | -0.33268 |
| 373397 | every4 | +0.05007 | -0.24822 |
| 571399 | freeze | +0.36075 | +0.07129 |
| 571399 | every8 | -0.04342 | -0.32506 |
| 571399 | every4 | +0.02501 | -0.24590 |
| 771427 | freeze | +0.39776 | +0.09637 |
| 771427 | every8 | -0.00631 | -0.29233 |
| 771427 | every4 | +0.03558 | -0.24003 |

## All outcomes in run order

### Seed 171137

[Log](tokens-171137.log) · [Job](tokens-171137.json) · 657,677 training targets · 21,978 validation targets · floor 35.583% · fastest eligible fixed 4.

| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| 6 | 32.902 | 39.302 | 49.594 | 2.587698 | 37.337% | 0.246 | True |
| every8 | 27.960 | 35.225 | 44.930 | 2.615754 | 36.400% | 1.183 | True |
| 12 | 64.157 | 71.497 | 81.052 | 2.639128 | 36.186% | 1.397 | True |
| freeze | 28.065 | 35.841 | 45.967 | 3.156334 | 25.007% | 12.576 | False |
| 4 | 22.723 | 27.941 | 37.174 | 2.562149 | 37.583% | 0.000 | True |
| 10 | 53.962 | 60.497 | 69.651 | 2.628897 | 36.136% | 1.447 | True |
| every4 | 33.308 | 40.819 | 50.593 | 2.596191 | 37.196% | 0.387 | True |
| 5 | 27.930 | 33.765 | 43.672 | 2.579639 | 37.101% | 0.482 | True |

### Seed 373397

[Log](tokens-373397.log) · [Job](tokens-373397.json) · 654,758 training targets · 21,978 validation targets · floor 36.329% · fastest eligible fixed 4.

| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| 5 | 28.019 | 35.261 | 47.135 | 2.540984 | 38.316% | 0.014 | True |
| every4 | 33.464 | 43.262 | 54.620 | 2.568843 | 37.588% | 0.742 | True |
| 10 | 54.659 | 63.691 | 74.832 | 2.598122 | 37.001% | 1.329 | True |
| 4 | 22.973 | 29.592 | 39.960 | 2.538082 | 38.329% | 0.000 | True |
| freeze | 28.471 | 37.520 | 47.744 | 3.137259 | 24.902% | 13.427 | False |
| 12 | 65.261 | 74.629 | 85.665 | 2.610719 | 36.841% | 1.488 | True |
| every8 | 28.500 | 37.777 | 48.703 | 2.558958 | 37.902% | 0.428 | True |
| 6 | 33.412 | 40.652 | 50.920 | 2.556225 | 37.911% | 0.419 | True |

### Seed 571399

[Log](tokens-571399.log) · [Job](tokens-571399.json) · 657,824 training targets · 21,978 validation targets · floor 36.124% · fastest eligible fixed 4.

| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| every4 | 33.166 | 40.387 | 49.850 | 2.586812 | 37.319% | 0.805 | True |
| 4 | 22.596 | 27.695 | 36.961 | 2.545791 | 38.124% | 0.000 | True |
| 10 | 53.986 | 60.625 | 70.119 | 2.603021 | 37.023% | 1.101 | True |
| 5 | 28.010 | 33.358 | 42.625 | 2.561705 | 37.706% | 0.419 | True |
| freeze | 28.102 | 35.410 | 44.970 | 3.146564 | 25.107% | 13.018 | False |
| 12 | 64.493 | 71.709 | 81.163 | 2.621412 | 36.441% | 1.684 | True |
| 6 | 32.941 | 38.545 | 48.034 | 2.580721 | 36.982% | 1.142 | True |
| every8 | 28.093 | 35.424 | 44.856 | 2.585485 | 37.333% | 0.792 | True |

### Seed 771427

[Log](tokens-771427.log) · [Job](tokens-771427.json) · 657,468 training targets · 21,978 validation targets · floor 35.965% · fastest eligible fixed 4.

| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| every8 | 28.311 | 39.674 | 53.859 | 2.623180 | 37.392% | 0.573 | True |
| 6 | 33.292 | 41.384 | 53.909 | 2.617837 | 37.164% | 0.801 | True |
| 12 | 65.036 | 75.312 | 88.371 | 2.661255 | 36.477% | 1.488 | True |
| freeze | 28.715 | 40.050 | 52.835 | 3.183643 | 25.284% | 12.681 | False |
| 5 | 28.329 | 36.316 | 48.839 | 2.612728 | 37.756% | 0.209 | True |
| 10 | 54.774 | 64.549 | 76.821 | 2.650524 | 36.637% | 1.329 | True |
| 4 | 22.879 | 29.506 | 42.056 | 2.601594 | 37.965% | 0.000 | True |
| every4 | 33.885 | 44.095 | 55.549 | 2.618778 | 37.023% | 0.942 | True |

Service cost USD 0.386189 before promotions. Within-arm times include setup, fingerprints, capture, switching, development checks and final export with reload and rescoring. Shared startup, data preparation, CPU base creation and disposable warm-up are excluded.

[Frozen protocol](../../selective_protocol.md) · [Training](../../selective_train.py) · [All checks](tokens.csv)
