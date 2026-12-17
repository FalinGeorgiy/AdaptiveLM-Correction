# 297M parameters, code tokens · gradient routing

**Primary wins 0/3.** The gradient controller must satisfy the final accuracy allowance and finish strictly earlier than the fastest eligible fixed model on every seed. The comparator can vary by seed. The ranking is exploratory and uses development data only.

One RTX A6000 per paired allocation. Width 1,408, 12 blocks, AdamW peak LR 0.0003, batch 8, 3,072 updates, deterministic CUDA Graphs. Fixed models retain only their active layers for training and export. The intermittent arms use 2 blocks except for 320 full updates. They evaluate and export all 12 blocks. The first block is always retained. Grad chooses the others from AdamW moments. Prefix always keeps the first 2.

Pass times include model copying, graph construction, routing, scoring, both saves, clearing, reloading and rescoring. Shared startup, data preparation and a disposable warm-up are excluded. Peak is PyTorch allocated memory including the GPU base copy. These are medians, except for the worst loss and counts. BPB is shown separately from the two-point floor.

| Arm | Parameters at export | Pass s | Updates s | BPB | Accuracy | Worst loss (pp) | Eligible | Peak GiB | vs full | vs fastest eligible fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 35,519,616 | 24.959 | 22.283 | 2.17399 | 47.770% | +0.000 | 3/3 | 2.31 | 8.720× | 1.000× |
| 2 | 59,321,856 | 42.903 | 38.200 | 2.16851 | 47.479% | +0.291 | 3/3 | 2.31 | 5.081× | 0.584× |
| 3 | 83,124,096 | 60.166 | 54.128 | 2.21069 | 46.788% | +1.192 | 3/3 | 2.63 | 3.617× | 0.413× |
| 4 | 106,926,336 | 76.551 | 68.986 | 2.22099 | 46.319% | +2.280 | 2/3 | 3.03 | 2.847× | 0.326× |
| 5 | 130,728,576 | 94.756 | 85.126 | 2.22887 | 45.773% | +2.321 | 2/3 | 3.43 | 2.297× | 0.263× |
| 6 | 154,530,816 | 111.457 | 100.395 | 2.23565 | 45.828% | +2.234 | 2/3 | 3.82 | 1.953× | 0.223× |
| 10 | 249,739,776 | 182.734 | 164.251 | 2.28207 | 44.522% | +3.249 | 0/3 | 5.42 | 1.192× | 0.137× |
| 12 | 297,344,256 | 217.644 | 196.303 | 2.28159 | 44.881% | +3.290 | 0/3 | 6.22 | 1.000× | 0.115× |
| prefix | 297,344,256 | 76.398 | 54.772 | 2.20306 | 46.574% | +1.520 | 3/3 | 5.73 | 2.858× | 0.328× |
| grad | 297,344,256 | 76.458 | 55.348 | 2.21860 | 46.506% | +1.647 | 3/3 | 5.73 | 2.852× | 0.326× |

![Gradient comparisons and masks](code.svg)

## Time to the joint checkpoint target

Require BPB ≤ 2.55 and accuracy ≥ 38%. Only steps 1,536 and 3,072 include verified checkpoints. Use the first qualifying checkpoint for each arm. The fastest fixed hit is selected independently from the pass-time comparator. Misses have no time ratio. No interpolation or inference about convergence.

| Seed | Fastest fixed hit | Fixed s | Grad s | Prefix s | Fixed / grad |
|---:|---:|---:|---:|---:|---:|
| 245477 | 1 | 12.472 | 76.320 | 34.660 | 0.163× |
| 459677 | 1 | 12.567 | 76.458 | 77.194 | 0.164× |
| 663263 | 1 | 12.597 | 35.259 | 35.225 | 0.357× |

## What did the gradient choice add?

Reference time divided by gradient time. Above one favors gradient routing on duration. Quality differences are gradient minus reference. Intervals use Student t on the log ratios across paired seeds. With three seeds the intervals are descriptive, unadjusted for model selection and highly uncertain. No interval is reported for the single pilot.

| Reference | Median ratio | Geometric ratio [95% interval] | Median Δ accuracy (pp) | Median Δ BPB | Faster |
|---|---:|---:|---:|---:|---:|
| prefix | 0.999× | 0.999 [0.974, 1.025] | -0.196 | +0.01958 | 1/3 |
| best | 0.326× | 0.326 [0.322, 0.331] | -1.588 | +0.05224 | 0/3 |
| 1 | 0.326× | 0.326 [0.322, 0.331] | -1.588 | +0.05224 | 0/3 |
| 2 | 0.561× | 0.559 [0.549, 0.569] | -1.433 | +0.04900 | 0/3 |
| 3 | 0.788× | 0.788 [0.782, 0.794] | -0.396 | +0.01536 | 0/3 |
| 4 | 1.001× | 1.001 [0.999, 1.004] | +0.319 | -0.00132 | 3/3 |
| 5 | 1.242× | 1.239 [1.226, 1.253] | +0.733 | -0.01027 | 3/3 |
| 6 | 1.458× | 1.461 [1.446, 1.476] | +0.587 | -0.01705 | 3/3 |
| 10 | 2.394× | 2.391 [2.375, 2.406] | +1.401 | -0.05577 | 3/3 |
| 12 | 2.852× | 2.851 [2.841, 2.861] | +1.643 | -0.05259 | 3/3 |

## All endpoints in execution order

### Seed 245477

[Log](code-245477.log) · [Job](code-245477.json) · 1,970,604 valid training targets · 21,978 development targets · accuracy floor 45.502% · fastest eligible fixed **1** · gradient win **False**.

Gradient routing used 3 different sparse masks over 12 periods. It changed masks 3 times and selected a non-prefix mask in 6 periods. Both intermittent arms made 9,344 training block calls. The following counts are actual optimizer updates by block in index order.

3072, 1632, 320, 320, 320, 320, 320, 320, 320, 320, 560, 1520.

| Arm | Update s | Pass s | BPB | Accuracy | Loss (pp) | Within 2 pp | Earliest verified hit s |
|---|---:|---:|---:|---:|---:|---|---:|
| 4 | 67.702 | 76.353 | 2.23038 | 45.222% | +2.280 | False | 38.339 |
| grad | 55.108 | 76.321 | 2.22906 | 45.855% | +1.647 | True | 76.320 |
| 2 | 38.062 | 42.322 | 2.18006 | 47.334% | +0.168 | True | 21.240 |
| 6 | 100.395 | 111.255 | 2.22940 | 45.268% | +2.234 | False | 55.768 |
| 12 | 196.303 | 217.644 | 2.28165 | 44.212% | +3.290 | False | 108.935 |
| prefix | 54.772 | 75.502 | 2.20306 | 46.374% | +1.128 | True | 34.660 |
| 1 | 22.198 | 24.761 | 2.17682 | 47.502% | +0.000 | True | 12.472 |
| 5 | 85.126 | 94.756 | 2.22741 | 45.532% | +1.970 | True | 47.288 |
| 3 | 54.233 | 60.166 | 2.21069 | 46.424% | +1.078 | True | 30.223 |
| 10 | 164.694 | 182.734 | 2.28483 | 44.454% | +3.049 | False | 91.392 |

### Seed 459677

[Log](code-459677.log) · [Job](code-459677.json) · 1,971,378 valid training targets · 21,978 development targets · accuracy floor 45.770% · fastest eligible fixed **1** · gradient win **False**.

Gradient routing used 4 different sparse masks over 12 periods. It changed masks 4 times and selected a non-prefix mask in 3 periods. Both intermittent arms made 9,344 training block calls. The following counts are actual optimizer updates by block in index order.

3072, 2480, 320, 320, 320, 320, 320, 560, 560, 320, 320, 432.

| Arm | Update s | Pass s | BPB | Accuracy | Loss (pp) | Within 2 pp | Earliest verified hit s |
|---|---:|---:|---:|---:|---:|---|---:|
| 10 | 163.591 | 182.232 | 2.28207 | 44.522% | +3.249 | False | 91.399 |
| 3 | 54.119 | 60.412 | 2.21082 | 46.788% | +0.983 | True | 30.128 |
| 5 | 85.412 | 95.064 | 2.23707 | 45.859% | +1.911 | True | 47.590 |
| 1 | 22.283 | 24.959 | 2.17399 | 47.770% | +0.000 | True | 12.567 |
| prefix | 54.880 | 77.194 | 2.19386 | 46.833% | +0.937 | True | 77.194 |
| 12 | 195.952 | 217.632 | 2.28159 | 44.881% | +2.889 | False | 217.631 |
| 6 | 100.403 | 111.457 | 2.24675 | 45.828% | +1.943 | True | 55.814 |
| 2 | 38.370 | 42.903 | 2.16851 | 47.479% | +0.291 | True | 21.580 |
| grad | 55.687 | 76.458 | 2.21344 | 46.638% | +1.133 | True | 76.458 |
| 4 | 69.118 | 76.551 | 2.22099 | 46.319% | +1.451 | True | 38.372 |

### Seed 663263

[Log](code-663263.log) · [Job](code-663263.json) · 1,970,845 valid training targets · 21,978 development targets · accuracy floor 46.094% · fastest eligible fixed **1** · gradient win **False**.

Gradient routing used 2 different sparse masks over 12 periods. It changed masks 1 times and selected a non-prefix mask in 1 periods. Both intermittent arms made 9,344 training block calls. The following counts are actual optimizer updates by block in index order.

3072, 2960, 320, 320, 432, 320, 320, 320, 320, 320, 320, 320.

| Arm | Update s | Pass s | BPB | Accuracy | Loss (pp) | Within 2 pp | Earliest verified hit s |
|---|---:|---:|---:|---:|---:|---|---:|
| prefix | 54.017 | 76.398 | 2.21808 | 46.574% | +1.520 | True | 35.225 |
| 10 | 164.251 | 183.154 | 2.26409 | 45.750% | +2.343 | False | 91.840 |
| 3 | 54.128 | 60.100 | 2.20323 | 46.901% | +1.192 | True | 30.148 |
| 1 | 22.310 | 25.089 | 2.16213 | 48.094% | +0.000 | True | 12.597 |
| grad | 55.348 | 76.498 | 2.21860 | 46.506% | +1.588 | True | 35.259 |
| 5 | 85.100 | 94.325 | 2.22887 | 45.773% | +2.321 | False | 47.221 |
| 4 | 68.986 | 76.687 | 2.21600 | 46.578% | +1.515 | True | 38.363 |
| 12 | 196.371 | 218.340 | 2.26290 | 45.018% | +3.076 | False | 109.249 |
| 6 | 100.386 | 112.317 | 2.23565 | 46.187% | +1.906 | True | 56.124 |
| 2 | 38.200 | 42.968 | 2.16342 | 47.939% | +0.155 | True | 21.654 |

Service cost USD 0.597480 before promotions. This experiment evaluates short training on the signal split. It does not measure held-out code generation or a full pretraining run.

[Protocol](../../gradient_protocol.md) · [Code](../../gradient_train.py) · [Every check](code.csv) · [Every score and mask](code-routes.csv)
