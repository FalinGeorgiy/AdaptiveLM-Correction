# A second corpus and 4,096 updates with reload verification

**The single-pair rule passed.** Time through reload and validation changed by a factor of 1.924× (full divided by growth). Test BPB changed by -0.10100, and test accuracy by +1.991 percentage points. The rule requires less time, no higher validation or test BPB and no lower test accuracy.

Both schedules used seed 927181, the same full initial state and batch order. Growth ran first. This comparison uses fresh projects, a longer schedule and a different timer. One ordered pair provides no seed interval. It is separate from the [four paired trials](../stream/README.md).

## What changed

- One pass over 32,768 unique 129-byte windows from curl and Abseil, totaling 4,194,304 training targets. Each language supplies half the windows. The validation and test sets cover 65,536 and 131,072 targets in separate files. Exact matches with the smaller study are excluded.
- Both models have 113,849,856 parameters. The first 3,072 growth steps use four active blocks, then all 16 train for 1,024 steps. Full depth trains all blocks from step one. AdamW settings match with a 128-step warmup and a cosine tail over the longer schedule.
- Both ran on Tesla T4 in Google Colab, PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18 and NumPy 2.4.6. Power settings and competing load were unobserved.

## Costs and quality

| Schedule | Fit s | Through write s | Through reload s | Peak allocated GiB | Validation BPB | Validation acc. | Test BPB | Test acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 396.81 | 409.05 | 413.47 | 2.08 | 1.80661 | 66.072% | 1.94515 | 64.180% |
| grow | 198.67 | 210.25 | 214.85 | 2.08 | 1.71931 | 67.810% | 1.84415 | 66.171% |

Fit-only ratio 1.997×. The complete timer saved 198.62 seconds (48.0%) on this run. The fit includes data transfer, model construction, initial fingerprint, training and 33 full validation passes. The complete timer adds fit preparation, final checks, saving the state dict, restoring into another model in the same process, checking its hash and repeating validation. Common downloads, sampling, warm-up, test scoring and metric export are excluded. Disk caching can affect the timings. Neither checkpoint includes optimizer state.

| Schedule | First step ≤ 2.50 BPB | Seconds to target | Best BPB (step) | Retries | Checkpoint bytes | Estimated TFLOP |
|---|---:|---:|---:|---:|---:|---:|
| full | 1536 | 151.39 | 1.80661 (4096) | 0 | 455,444,148 | 2865.13 |
| grow | 1280 | 45.46 | 1.71931 (4096) | 0 | 455,444,148 | 1260.47 |

All validation scores use the full forward pass at a resolution of 128 updates. Training work is a 6ND proxy for active parameters. It excludes validation, attention score products, retries and optimizer cost. A single fixed-length comparison cannot establish time to convergence.

[Protocol](../../depth_protocol.md) · [Measured logs](runs/) · [Environment](manifest.json) · [Run instructions](../../BENCHMARKS.md)

## Did activating the additional blocks help?

A separate exploratory control trained four blocks throughout on the same initial state and batch sequence. It ran last. All 16 blocks stayed resident and participated in validation and the checkpoint. The last 12 remained exact identities, so only 28,832,256 parameters were active during training. A packaged four-block network would have different storage and inference costs.

| Schedule | Validation BPB at step 3,072 | Final validation BPB | Test BPB | Test accuracy | Fit s | Through reload s |
|---|---:|---:|---:|---:|---:|---:|
| four | 1.83740 | 1.71077 | 1.83395 | 66.299% | 132.69 | 146.82 |
| grow | 1.83543 | 1.71931 | 1.84415 | 66.171% | 198.67 | 214.85 |

The validation BPB gap (growth minus four) immediately before activation was -0.001971. Matching weights and input order did not guarantee identical training trajectories. At update 3,200, the first check after activation, growth scored 1.85369 BPB and four scored 1.82121. Four had lower validation BPB at 8 of 8 checks after activation. These are repeated observations from the same runs.

Growth minus four active blocks at the end gave +0.01020 test BPB and -0.128 test accuracy percentage points, at an additional 68.03 seconds through reload. One run per schedule cannot separate the effect of activation from run variability or estimate a seed interval. The control is excluded from the primary rule. [Raw supplemental record](four/runs/927181-four.json).
