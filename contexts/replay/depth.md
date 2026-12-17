# CUDA graph depth comparison

Each seed uses one GPU allocation for the ten schedules. The comparator is full depth with graph replay on the same allocation. Time covers setup, capture, probes, target checks, checkpoint writing and reload. Accuracy and BPB use development data. The joint target requires at most 1.65 BPB and at least 69% accuracy at the same check. Lower BPB is better.

| Schedule | Median pass s | Median pass ratio | Median BPB | Median accuracy | Joint hits | Paired target wins | Endpoint parity |
|---|---:|---:|---:|---:|---:|---:|---:|
| graph | 58.172 | 1.000× | 1.626492 | 69.180% | 2/3 | — | 3/3 |
| staged | 39.662 | 1.464× | 1.735896 | 66.953% | 0/3 | — | 0/3 |
| auto | 37.605 | 1.575× | 1.744081 | 66.931% | 0/3 | — | 0/3 |
| late | 27.816 | 2.097× | 1.749782 | 66.837% | 0/3 | — | 0/3 |
| renew | 41.248 | 1.417× | 1.736370 | 66.861% | 0/3 | — | 0/3 |
| early | 56.251 | 1.034× | 1.708304 | 67.392% | 0/3 | — | 0/3 |
| fork | 26.742 | 2.205× | 1.749424 | 66.806% | 0/3 | — | 0/3 |
| four | 23.014 | 2.528× | 1.749424 | 66.806% | 0/3 | — | 0/3 |
| six | 31.061 | 1.878× | 1.699734 | 67.734% | 0/3 | — | 0/3 |
| eight | 40.589 | 1.437× | 1.664630 | 68.127% | 0/3 | — | 0/3 |

Ratios divide full graph time by candidate time within a seed. Shorter passes with misses are not improvements in time to target. A paired win requires both models to reach the joint target. Endpoint parity separately requires no higher BPB and no lower accuracy. Hits for an expanding method require all twelve blocks. A controller that stays shallow is a shallow result.

![Pass times and target outcomes](depth.svg)

## Paired differences from full depth

Mean difference across paired seeds with descriptive 95% Student intervals. Time ratios are geometric means on the log scale. Positive BPB or negative accuracy differences indicate worse quality. Three pairs give unstable intervals and these nine exploratory contrasts have no multiplicity correction.

| Candidate | Pass ratio | Δ BPB | Δ accuracy (pp) | Peak allocated MiB, median |
|---|---:|---:|---:|---:|
| staged | 1.472 [1.427, 1.518] | 0.120 [0.094, 0.147] | -2.169 [-2.470, -1.868] | 777.9 |
| auto | 1.545 [1.413, 1.689] | 0.130 [0.101, 0.158] | -2.180 [-2.601, -1.759] | 778.4 |
| late | 2.103 [2.048, 2.160] | 0.135 [0.107, 0.163] | -2.275 [-2.654, -1.895] | 777.9 |
| renew | 1.406 [1.317, 1.500] | 0.122 [0.093, 0.151] | -2.175 [-2.671, -1.679] | 777.9 |
| early | 1.037 [1.017, 1.057] | 0.087 [0.050, 0.125] | -1.532 [-2.189, -0.875] | 777.9 |
| fork | 2.203 [2.138, 2.270] | 0.135 [0.106, 0.163] | -2.293 [-2.722, -1.864] | 626.5 |
| four | 2.538 [2.472, 2.606] | 0.135 [0.106, 0.163] | -2.293 [-2.722, -1.864] | 551.3 |
| six | 1.883 [1.848, 1.919] | 0.080 [0.044, 0.117] | -1.373 [-2.489, -0.258] | 608.0 |
| eight | 1.429 [1.350, 1.512] | 0.044 [0.005, 0.083] | -0.906 [-1.570, -0.243] | 664.6 |

## Fixed depth at equal budgets

Last shared observation budget per seed and axis. Select the lowest BPB among the latest available checks at or before that budget. Use all four fixed prefixes and no interpolation. The FLOP estimate includes dense training work only. This exploratory comparison excludes final I/O and cannot identify the best time to grow.

| Seed | Budget | Best depth | Update | BPB | Accuracy |
|---:|---|---:|---:|---:|---:|
| 782903 | 6,144 updates | 12 | 6,144 | 1.632536 | 68.646% |
| 782903 | 22.904 s | 6 | 4,352 | 1.765446 | 66.653% |
| 782903 | 170.699 TFLOP | 4 | 6,144 | 1.768677 | 66.510% |
| 468701 | 6,144 updates | 12 | 6,144 | 1.603876 | 69.180% |
| 468701 | 22.361 s | 4 | 6,144 | 1.749424 | 66.916% |
| 468701 | 170.699 TFLOP | 4 | 6,144 | 1.749424 | 66.916% |
| 953021 | 6,144 updates | 12 | 6,144 | 1.626492 | 69.284% |
| 953021 | 22.863 s | 4 | 6,144 | 1.749087 | 66.806% |
| 953021 | 170.699 TFLOP | 4 | 6,144 | 1.749087 | 66.806% |

## When does full depth lead?

Exploratory diagnostic. Find the first update after which the full model always leads the prefix by at least 0.005 BPB with no lower accuracy at equal updates, including that first check. Require three or more consecutive checks through the end. Then compare full minus prefix at the end of their shared clock and work ranges. Positive BPB and negative accuracy differences favor the prefix.

| Seed | Prefix | Start of sustained lead at equal steps | Full steps at clock limit | Δ BPB (time) | Δ pp (time) | Full steps at work limit | Δ BPB (work) | Δ pp (work) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 782903 | 4 | 768 | 2,048 | +0.13502 | -2.878 | 2,048 | +0.13502 | -2.878 |
| 782903 | 6 | 768 | 3,072 | +0.07672 | -1.572 | 3,072 | +0.07672 | -1.572 |
| 782903 | 8 | 512 | 4,096 | +0.02992 | -0.583 | 4,096 | +0.02992 | -0.583 |
| 468701 | 4 | 768 | 2,304 | +0.10413 | -2.188 | 2,048 | +0.14345 | -3.140 |
| 468701 | 6 | 768 | 3,072 | +0.07638 | -1.819 | 3,072 | +0.07638 | -1.819 |
| 468701 | 8 | 1,536 | 4,352 | +0.00052 | -0.320 | 4,096 | +0.01752 | -0.394 |
| 953021 | 4 | 768 | 2,304 | +0.11840 | -2.518 | 2,048 | +0.16097 | -3.104 |
| 953021 | 6 | 1,024 | 3,072 | +0.09519 | -1.642 | 3,072 | +0.09519 | -1.642 |
| 953021 | 8 | 1,536 | 4,096 | +0.04820 | -0.992 | 4,096 | +0.04820 | -0.992 |

The prefix reaches 6,144 updates at both pairwise limits. Check spacing is 256 updates, so the latest eligible full-depth point can leave unused time or work. These are independent trajectories. A lasting gap at matched steps does not predict the payoff from activating new blocks in a trained prefix.

## Seed-level measurements

### Seed 782903

Control final hash matches the separate replay job: True. [Measurements](depth-782903.log) · [Job](depth-782903.json)

| Arm in run order | Active blocks | Final BPB | Accuracy | Pass s | Verified target s | Discarded steps | Probe s |
|---|---|---:|---:|---:|---:|---:|---:|
| graph | 12 | 1.632536 | 68.646% | 59.213 | miss | 0 | 0.000 |
| staged | 4 → 6 after 2,048 → 8 after 3,072 → 12 after 4,096 | 1.753692 | 66.617% | 39.662 | miss | 0 | 0.000 |
| auto | 4 → 12 after 4,096 | 1.764188 | 66.660% | 37.605 | miss | 0 | 0.000 |
| late | 4 → 12 after 5,376 | 1.769295 | 66.489% | 27.816 | miss | 0 | 0.000 |
| renew | 4 → 6 after 2,048 → 8 after 3,072 → 12 after 4,096 | 1.756688 | 66.699% | 41.248 | miss | 0 | 0.000 |
| early | 4 → 12 after 512 | 1.713594 | 67.386% | 56.611 | miss | 0 | 0.000 |
| fork | 4 | 1.768677 | 66.510% | 26.852 | miss | 129 | 3.700 |
| four | 4 | 1.768677 | 66.510% | 23.052 | miss | 0 | 0.000 |
| six | 6 | 1.699232 | 67.734% | 31.169 | miss | 0 | 0.000 |
| eight | 8 | 1.664299 | 68.048% | 40.657 | miss | 0 | 0.000 |

### Seed 468701

Control final hash matches the separate replay job: True. [Measurements](depth-468701.log) · [Job](depth-468701.json)

| Arm in run order | Active blocks | Final BPB | Accuracy | Pass s | Verified target s | Discarded steps | Probe s |
|---|---|---:|---:|---:|---:|---:|---:|
| eight | 8 | 1.665339 | 68.127% | 40.589 | miss | 0 | 0.000 |
| six | 6 | 1.699734 | 67.783% | 30.111 | miss | 0 | 0.000 |
| four | 4 | 1.749424 | 66.916% | 22.461 | miss | 0 | 0.000 |
| fork | 4 | 1.749424 | 66.916% | 25.381 | miss | 129 | 2.985 |
| early | 4 → 12 after 512 | 1.708304 | 67.392% | 54.863 | miss | 0 | 0.000 |
| renew | 4 → 6 after 2,048 → 8 after 3,072 → 12 after 4,096 | 1.736370 | 66.861% | 39.910 | miss | 0 | 0.000 |
| late | 4 → 12 after 5,376 | 1.749307 | 66.962% | 26.971 | miss | 0 | 0.000 |
| auto | 4 → 12 after 4,096 | 1.744081 | 66.931% | 35.793 | miss | 0 | 0.000 |
| staged | 4 → 6 after 2,048 → 8 after 3,072 → 12 after 4,096 | 1.734755 | 66.953% | 38.638 | miss | 0 | 0.000 |
| graph | 12 | 1.603876 | 69.180% | 56.550 | 54.106 | 0 | 0.000 |

### Seed 953021

Control final hash matches the separate replay job: True. [Measurements](depth-953021.log) · [Job](depth-953021.json)

| Arm in run order | Active blocks | Final BPB | Accuracy | Pass s | Verified target s | Discarded steps | Probe s |
|---|---|---:|---:|---:|---:|---:|---:|
| renew | 4 → 6 after 2,048 → 8 after 3,072 → 12 after 4,096 | 1.735871 | 67.026% | 42.611 | miss | 0 | 0.000 |
| early | 4 → 12 after 512 | 1.702814 | 67.737% | 56.251 | miss | 0 | 0.000 |
| fork | 4 | 1.749087 | 66.806% | 26.742 | miss | 129 | 3.650 |
| four | 4 | 1.749087 | 66.806% | 23.014 | miss | 0 | 0.000 |
| six | 6 | 1.704465 | 67.474% | 31.061 | miss | 0 | 0.000 |
| eight | 8 | 1.664630 | 68.216% | 40.486 | miss | 0 | 0.000 |
| graph | 12 | 1.626492 | 69.284% | 58.172 | 53.226 | 0 | 0.000 |
| staged | 4 → 6 after 2,048 → 8 after 3,072 → 12 after 4,096 | 1.735896 | 67.035% | 39.862 | miss | 0 | 0.000 |
| auto | 4 → 12 after 3,840 | 1.743867 | 66.980% | 39.248 | miss | 0 | 0.000 |
| late | 4 → 12 after 5,376 | 1.749782 | 66.837% | 27.898 | miss | 0 | 0.000 |

API-attributed cost for the depth jobs USD 0.233631 before promotions. The execution pairs are reported separately.

No held-out testing or independent tuning. The fork uses the development signal to select branches. A comparison on fresh projects is needed to evaluate generalization. [Design](../../replay_depth.md) · [Full-depth execution pairs](README.md)
