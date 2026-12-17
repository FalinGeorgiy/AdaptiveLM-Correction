# Online depth selection at 114M on Git and RocksDB

**Auto vs full failed. Auto vs four failed.** Each check requires that auto reaches full depth, finishes sooner through reload, and has no higher BPB or lower accuracy on either watch or test. These are endpoint comparisons on one seed.

The runs used 113,849,856 resident parameters and 28,832,256 active in the short phase. Seed 425863, execution order auto → four → full. Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18 and NumPy 2.4.6. Each arm used identical starting weights and 8,388,608 next-byte targets in the same order. Only signal BPB can change the schedule. Watch and test files are separate.

## Endpoints

| Arm | Updates at four | At full depth | Fit s | Through write s | Through reload s | Watch BPB | Watch accuracy | Test BPB | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 0 | 8,192 | 767.70 | 775.62 | 779.97 | 1.407876 | 72.090% | 1.328937 | 73.570% |
| auto | 4,096 | 4,096 | 493.65 | 501.27 | 505.83 | 1.414389 | 72.108% | 1.334987 | 73.484% |
| four | 8,192 | 0 | 241.70 | 249.59 | 254.13 | 1.408833 | 72.063% | 1.332317 | 73.582% |

Fit includes setup, training and 33 rounds of two validations at full depth. Through reload also covers counters, fingerprints, saving, reloading and verifying watch scores. Common data preparation, warm-up, metric export and the final test are outside these timers. Checkpoints contain model weights only.

| Candidate vs control | Speed ratio | Time saved | GPU seconds saved | Test BPB change | Accuracy change (pp) |
|---|---:|---:|---:|---:|---:|
| auto vs full | 1.542× | +35.15% | +274.14 | +0.006050 | -0.086 |
| auto vs four | 0.502× | -99.05% | -251.70 | +0.002670 | -0.098 |
| full vs four | 0.326× | -206.92% | -525.84 | -0.003379 | -0.012 |

## Did four blocks run out of capacity?

Auto enabled 12 blocks after step 4,096. Trailing 1,024-step gains in signal BPB were 0.099174 and 0.096194, both below 0.10. Watch BPB went from 1.727597 at activation to 1.738785 at the first subsequent check.

A crossover requires three consecutive checks with a lead of at least 0.005 watch BPB and no lower accuracy at equal steps. We show the first check in that sequence. For auto only checks after activation can count.

| Compared with four | Crossover step | Lead held to end | Final test BPB and accuracy no worse |
|---|---:|---|---|
| full | miss | — | no |
| auto | miss | — | no |

Four-block watch BPB improvement over the last 1,024 updates was +0.092622. The common learning rate starts decaying after step 6,144. Falling gains alone cannot identify a capacity limit.

![Watch loss by seconds and by update, with differences against four](comparison.svg)

## First watch BPB at or below 1.80 and resources

| Arm | Any active depth, step / time | Full active depth, step / time | Peak allocated GiB | Weight file bytes | Training TFLOP estimate | Retries |
|---|---:|---:|---:|---:|---:|---:|
| full | 3,584 / 338.54 s | 3,584 / 338.54 s | 2.11 | 455,444,148 | 5,730.3 | 0 |
| auto | 3,328 / 91.34 s | 4,352 / 137.09 s | 2.11 | 455,444,148 | 3,590.7 | 0 |
| four | 3,328 / 101.15 s | miss | 1.15 | 455,444,148 | 1,451.2 | 0 |

First hits use the 256-step grid and exclude subsequent saving. The 6ND estimate uses the active parameter count at each step. It excludes validation, attention score products, retries and optimizer cost. Peak memory is measured during fit. GPU seconds are wall time on one device, including host and I/O delays.

Repeated checks on one trajectory cannot give a seed interval. Run order, shared hardware load and I/O caches can affect the measurements. The task measures byte prediction on code with 128 positions. No experiment here establishes convergence, program correctness or an effect on billion-parameter models.

[Protocol](../../auto_protocol.md) · [Raw logs](runs/) · [Environment](manifest.json) · [Grid CSV](curve.csv) · [Reproduction](../../BENCHMARKS.md)
