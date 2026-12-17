# 1.40M parameters, byte pilot · gradient routing

**Primary wins 0/1.** The gradient controller must satisfy the final accuracy allowance and finish strictly earlier than the fastest eligible fixed model on every seed. The comparator can vary by seed. The ranking is exploratory and uses development data only.

One RTX A6000 per paired allocation. Width 96, 12 blocks, AdamW peak LR 0.003, batch 32, 8,192 updates, deterministic CUDA Graphs. Fixed models retain only their active layers for training and export. The intermittent arms use 4 blocks except for 640 full updates. They evaluate and export all 12 blocks. The first block is always retained. Grad chooses the others from AdamW moments. Prefix always keeps the first 4.

Pass times include model copying, graph construction, routing, scoring, both saves, clearing, reloading and rescoring. Shared startup, data preparation and a disposable warm-up are excluded. Peak is PyTorch allocated memory including the GPU base copy. These are medians, except for the worst loss and counts. BPB is shown separately from the two-point floor.

| Arm | Parameters at export | Pass s | Updates s | BPB | Accuracy | Worst loss (pp) | Eligible | Peak GiB | vs full | vs fastest eligible fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 173,088 | 9.360 | 8.483 | 2.27751 | 57.651% | +10.599 | 0/1 | 0.35 | 6.073× | 3.248× |
| 2 | 284,544 | 13.226 | 11.711 | 1.93008 | 63.797% | +4.453 | 0/1 | 0.36 | 4.298× | 2.299× |
| 3 | 396,000 | 17.039 | 15.087 | 1.86272 | 64.908% | +3.342 | 0/1 | 0.38 | 3.336× | 1.785× |
| 4 | 507,456 | 22.356 | 20.019 | 1.80914 | 65.628% | +2.621 | 0/1 | 0.39 | 2.543× | 1.360× |
| 5 | 618,912 | 26.420 | 23.433 | 1.78533 | 65.823% | +2.426 | 0/1 | 0.41 | 2.152× | 1.151× |
| 6 | 730,368 | 30.407 | 26.782 | 1.74152 | 66.916% | +1.334 | 1/1 | 0.42 | 1.870× | 1.000× |
| 10 | 1,176,192 | 47.764 | 41.879 | 1.69103 | 67.865% | +0.385 | 1/1 | 0.48 | 1.190× | 0.637× |
| 12 | 1,399,104 | 56.848 | 50.197 | 1.66983 | 68.250% | +0.000 | 1/1 | 0.51 | 1.000× | 0.535× |
| prefix | 1,399,104 | 29.741 | 23.159 | 1.78768 | 66.064% | +2.185 | 0/1 | 0.51 | 1.911× | 1.022× |
| grad | 1,399,104 | 35.438 | 28.543 | 1.95015 | 63.034% | +5.215 | 0/1 | 0.51 | 1.604× | 0.858× |

![Gradient comparisons and masks](pilot.svg)

## Time to the joint checkpoint target

Require BPB ≤ 1.80 and accuracy ≥ 65%. Only steps 4,096 and 8,192 include verified checkpoints. Use the first qualifying checkpoint for each arm. The fastest fixed hit is selected independently from the pass-time comparator. Misses have no time ratio. No interpolation or inference about convergence.

| Seed | Fastest fixed hit | Fixed s | Grad s | Prefix s | Fixed / grad |
|---:|---:|---:|---:|---:|---:|
| 245477 | 5 | 26.419 | Miss | 29.741 | — |

## What did the gradient choice add?

Reference time divided by gradient time. Above one favors gradient routing on duration. Quality differences are gradient minus reference. Intervals use Student t on the log ratios across paired seeds. With three seeds the intervals are descriptive, unadjusted for model selection and highly uncertain. No interval is reported for the single pilot.

| Reference | Median ratio | Geometric ratio [95% interval] | Median Δ accuracy (pp) | Median Δ BPB | Faster |
|---|---:|---:|---:|---:|---:|
| prefix | 0.839× | — | -3.030 | +0.16247 | 0/1 |
| best | 0.858× | — | -3.882 | +0.20863 | 0/1 |
| 1 | 0.264× | — | +5.383 | -0.32737 | 0/1 |
| 2 | 0.373× | — | -0.763 | +0.02006 | 0/1 |
| 3 | 0.481× | — | -1.874 | +0.08743 | 0/1 |
| 4 | 0.631× | — | -2.594 | +0.14101 | 0/1 |
| 5 | 0.746× | — | -2.789 | +0.16482 | 0/1 |
| 6 | 0.858× | — | -3.882 | +0.20863 | 0/1 |
| 10 | 1.348× | — | -4.831 | +0.25911 | 1/1 |
| 12 | 1.604× | — | -5.215 | +0.28031 | 1/1 |

## All endpoints in execution order

### Seed 245477

[Log](pilot-245477.log) · [Job](pilot-245477.json) · 33,554,432 valid training targets · 32,768 development targets · accuracy floor 66.250% · fastest eligible fixed **6** · gradient win **False**.

Gradient routing used 14 different sparse masks over 32 periods. It changed masks 16 times and selected a non-prefix mask in 32 periods. Both intermittent arms made 37,888 training block calls. The following counts are actual optimizer updates by block in index order.

8192, 1472, 1232, 1360, 1472, 5440, 2560, 6160, 3520, 2800, 1840, 1840.

| Arm | Update s | Pass s | BPB | Accuracy | Loss (pp) | Within 2 pp | Earliest verified hit s |
|---|---:|---:|---:|---:|---:|---|---:|
| 4 | 20.019 | 22.356 | 1.80914 | 65.628% | +2.621 | False | Miss |
| grad | 28.543 | 35.438 | 1.95015 | 63.034% | +5.215 | False | Miss |
| 2 | 11.711 | 13.226 | 1.93008 | 63.797% | +4.453 | False | Miss |
| 6 | 26.782 | 30.407 | 1.74152 | 66.916% | +1.334 | True | 30.407 |
| 12 | 50.197 | 56.848 | 1.66983 | 68.250% | +0.000 | True | 56.848 |
| prefix | 23.159 | 29.741 | 1.78768 | 66.064% | +2.185 | False | 29.741 |
| 1 | 8.483 | 9.360 | 2.27751 | 57.651% | +10.599 | False | Miss |
| 5 | 23.433 | 26.420 | 1.78533 | 65.823% | +2.426 | False | 26.419 |
| 3 | 15.087 | 17.039 | 1.86272 | 64.908% | +3.342 | False | Miss |
| 10 | 41.879 | 47.764 | 1.69103 | 67.865% | +0.385 | True | 47.763 |

Service cost USD 0.081519 before promotions. This experiment evaluates short training on the signal split. It does not measure held-out code generation or a full pretraining run.

[Protocol](../../gradient_protocol.md) · [Code](../../gradient_train.py) · [Every check](pilot.csv) · [Every score and mask](pilot-routes.csv)
