# 1.024B parameters, code tokens · gradient routing

**Primary wins 0/3.** The gradient controller must satisfy the final accuracy allowance and finish strictly earlier than the fastest eligible fixed model on every seed. The comparator can vary by seed. The ranking is exploratory and uses development data only.

One RTX A6000 per paired allocation. Width 2,048, 20 blocks, AdamW peak LR 0.0003, batch 8, 2,048 updates, deterministic CUDA Graphs. Fixed models retain only their active layers for training and export. The intermittent arms use 2 blocks except for 256 full updates. They evaluate and export all 20 blocks. The first block is always retained. Grad chooses the others from AdamW moments. Prefix always keeps the first 2.

Pass times include model copying, graph construction, routing, scoring, both saves, clearing, reloading and rescoring. Shared startup, data preparation and a disposable warm-up are excluded. Peak is PyTorch allocated memory including the GPU base copy. These are medians, except for the worst loss and counts. BPB is shown separately from the two-point floor.

| Arm | Parameters at export | Pass s | Updates s | BPB | Accuracy | Worst loss (pp) | Eligible | Peak GiB | vs full | vs fastest eligible fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67,393,536 | 30.030 | 26.185 | 2.31034 | 44.322% | +0.000 | 3/3 | 7.72 | 15.449× | 1.000× |
| 2 | 117,743,616 | 52.653 | 46.289 | 2.32930 | 43.416% | +1.151 | 3/3 | 7.72 | 8.754× | 0.570× |
| 3 | 168,093,696 | 76.172 | 66.888 | 2.35218 | 43.043% | +1.875 | 3/3 | 7.72 | 6.091× | 0.395× |
| 4 | 218,443,776 | 98.218 | 86.187 | 2.38291 | 42.115% | +2.325 | 0/3 | 7.72 | 4.693× | 0.306× |
| 5 | 268,793,856 | 122.099 | 107.684 | 2.39182 | 42.078% | +2.962 | 0/3 | 8.45 | 3.800× | 0.246× |
| 6 | 319,143,936 | 144.403 | 128.043 | 2.39575 | 41.623% | +3.039 | 0/3 | 9.30 | 3.199× | 0.207× |
| 10 | 520,544,256 | 236.848 | 208.710 | 2.44182 | 40.390% | +4.368 | 0/3 | 12.67 | 1.956× | 0.127× |
| 20 | 1,024,045,056 | 461.770 | 407.737 | 2.47033 | 39.676% | +5.228 | 0/3 | 21.11 | 1.000× | 0.065× |
| prefix | 1,024,045,056 | 146.710 | 91.407 | 2.37548 | 42.802% | +2.389 | 2/3 | 19.23 | 3.162× | 0.205× |
| grad | 1,024,045,056 | 149.268 | 92.166 | 2.36995 | 42.847% | +1.797 | 3/3 | 19.23 | 3.100× | 0.204× |

![Gradient comparisons and masks](billion.svg)

## Time to the joint checkpoint target

Require BPB ≤ 2.55 and accuracy ≥ 38%. Only steps 1,024 and 2,048 include verified checkpoints. Use the first qualifying checkpoint for each arm. The fastest fixed hit is selected independently from the pass-time comparator. Misses have no time ratio. No interpolation or inference about convergence.

| Seed | Fastest fixed hit | Fixed s | Grad s | Prefix s | Fixed / grad |
|---:|---:|---:|---:|---:|---:|
| 245477 | 1 | 29.726 | 145.966 | 144.059 | 0.204× |
| 459677 | 1 | 30.382 | 149.267 | 153.245 | 0.204× |
| 663263 | 1 | 30.030 | 149.638 | 146.710 | 0.201× |

## What did the gradient choice add?

Reference time divided by gradient time. Above one favors gradient routing on duration. Quality differences are gradient minus reference. Intervals use Student t on the log ratios across paired seeds. With three seeds the intervals are descriptive, unadjusted for model selection and highly uncertain. No interval is reported for the single pilot.

| Reference | Median ratio | Geometric ratio [95% interval] | Median Δ accuracy (pp) | Median Δ BPB | Faster |
|---|---:|---:|---:|---:|---:|
| prefix | 0.987× | 0.998 [0.938, 1.061] | +0.205 | -0.00106 | 1/3 |
| best | 0.204× | 0.203 [0.198, 0.207] | -1.643 | +0.06119 | 0/3 |
| 1 | 0.204× | 0.203 [0.198, 0.207] | -1.643 | +0.06119 | 0/3 |
| 2 | 0.355× | 0.355 [0.349, 0.360] | -0.646 | +0.04065 | 0/3 |
| 3 | 0.514× | 0.513 [0.505, 0.521] | -0.036 | +0.01684 | 0/3 |
| 4 | 0.663× | 0.662 [0.653, 0.671] | +0.528 | -0.01388 | 0/3 |
| 5 | 0.829× | 0.825 [0.805, 0.847] | +0.928 | -0.02279 | 0/3 |
| 6 | 0.969× | 0.975 [0.947, 1.003] | +1.224 | -0.02133 | 0/3 |
| 10 | 1.587× | 1.593 [1.562, 1.624] | +2.457 | -0.06740 | 3/3 |
| 20 | 3.100× | 3.117 [3.018, 3.219] | +3.171 | -0.09591 | 3/3 |

## All endpoints in execution order

### Seed 245477

[Log](billion-245477.log) · [Job](billion-245477.json) · 1,312,792 valid training targets · 21,978 development targets · accuracy floor 42.294% · fastest eligible fixed **1** · gradient win **False**.

Gradient routing used 2 different sparse masks over 8 periods. It changed masks 1 times and selected a non-prefix mask in 7 periods. Both intermittent arms made 8,704 training block calls. The following counts are actual optimizer updates by block in index order.

2048, 368, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 1936.

| Arm | Update s | Pass s | BPB | Accuracy | Loss (pp) | Within 2 pp | Earliest verified hit s |
|---|---:|---:|---:|---:|---:|---|---:|
| 4 | 85.838 | 97.035 | 2.39387 | 41.969% | +2.325 | False | 97.034 |
| grad | 92.166 | 145.966 | 2.36995 | 42.497% | +1.797 | True | 145.966 |
| 2 | 46.099 | 52.136 | 2.32930 | 43.143% | +1.151 | True | 52.136 |
| 6 | 128.043 | 144.173 | 2.42006 | 41.255% | +3.039 | False | 144.173 |
| 20 | 407.737 | 461.770 | 2.49384 | 39.066% | +5.228 | False | 461.769 |
| prefix | 91.407 | 144.060 | 2.38891 | 41.906% | +2.389 | False | 144.059 |
| 1 | 26.044 | 29.727 | 2.30876 | 44.294% | +0.000 | True | 29.726 |
| 5 | 107.681 | 120.974 | 2.41150 | 41.332% | +2.962 | False | 120.974 |
| 3 | 66.857 | 75.179 | 2.36786 | 42.420% | +1.875 | True | 75.179 |
| 10 | 208.710 | 234.577 | 2.46191 | 39.926% | +4.368 | False | 234.576 |

### Seed 459677

[Log](billion-459677.log) · [Job](billion-459677.json) · 1,314,551 valid training targets · 21,978 development targets · accuracy floor 42.490% · fastest eligible fixed **1** · gradient win **False**.

Gradient routing used 2 different sparse masks over 8 periods. It changed masks 1 times and selected a non-prefix mask in 8 periods. Both intermittent arms made 8,704 training block calls. The following counts are actual optimizer updates by block in index order.

2048, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 368, 1936, 256.

| Arm | Update s | Pass s | BPB | Accuracy | Loss (pp) | Within 2 pp | Earliest verified hit s |
|---|---:|---:|---:|---:|---:|---|---:|
| 10 | 207.383 | 236.848 | 2.44182 | 40.390% | +4.100 | False | 236.847 |
| 3 | 66.888 | 76.721 | 2.34703 | 43.334% | +1.156 | True | 76.720 |
| 5 | 107.825 | 124.145 | 2.38450 | 42.088% | +2.402 | False | 124.144 |
| 1 | 26.185 | 30.383 | 2.31115 | 44.490% | +0.000 | True | 30.382 |
| prefix | 91.485 | 153.246 | 2.37548 | 42.843% | +1.647 | True | 153.245 |
| 20 | 406.573 | 460.914 | 2.47033 | 39.676% | +4.814 | False | 460.914 |
| 6 | 127.784 | 144.403 | 2.39575 | 41.623% | +2.867 | False | 144.403 |
| 2 | 46.289 | 52.653 | 2.31605 | 43.948% | +0.541 | True | 52.652 |
| grad | 92.250 | 149.268 | 2.37442 | 42.847% | +1.643 | True | 149.267 |
| 4 | 86.187 | 98.218 | 2.37829 | 42.488% | +2.002 | False | 98.217 |

### Seed 663263

[Log](billion-663263.log) · [Job](billion-663263.json) · 1,311,912 valid training targets · 21,978 development targets · accuracy floor 42.322% · fastest eligible fixed **1** · gradient win **False**.

Gradient routing used 1 different sparse masks over 8 periods. It changed masks 0 times and selected a non-prefix mask in 8 periods. Both intermittent arms made 8,704 training block calls. The following counts are actual optimizer updates by block in index order.

2048, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 2048.

| Arm | Update s | Pass s | BPB | Accuracy | Loss (pp) | Within 2 pp | Earliest verified hit s |
|---|---:|---:|---:|---:|---:|---|---:|
| prefix | 91.058 | 146.710 | 2.36727 | 42.802% | +1.520 | True | 146.710 |
| 10 | 208.966 | 237.131 | 2.42441 | 40.977% | +3.344 | False | 237.130 |
| 3 | 66.898 | 76.172 | 2.35218 | 43.043% | +1.279 | True | 76.171 |
| 1 | 26.196 | 30.030 | 2.31034 | 44.322% | +0.000 | True | 30.030 |
| grad | 92.112 | 149.639 | 2.36902 | 43.007% | +1.315 | True | 149.638 |
| 5 | 107.684 | 122.099 | 2.39182 | 42.078% | +2.243 | False | 122.099 |
| 4 | 86.952 | 99.187 | 2.38291 | 42.115% | +2.207 | False | 99.186 |
| 20 | 408.464 | 463.928 | 2.46143 | 39.858% | +4.464 | False | 463.928 |
| 6 | 128.315 | 145.026 | 2.38814 | 42.247% | +2.075 | False | 145.026 |
| 2 | 46.320 | 53.100 | 2.34574 | 43.416% | +0.905 | True | 53.100 |

Service cost USD 0.909038 before promotions. This experiment evaluates short training on the signal split. It does not measure held-out code generation or a full pretraining run.

[Protocol](../../gradient_protocol.md) · [Code](../../gradient_train.py) · [Every check](billion.csv) · [Every score and mask](billion-routes.csv)
