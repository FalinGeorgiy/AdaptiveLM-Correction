# AdamW and Muon at a fixed budget

All 16 runs use the same 113,849,856-parameter Transformer on a Tesla T4. Each sees 32,768 training targets in eight updates. Each seed has identical starting weights across optimizers within each initialization and identical data order across all four methods. See the [protocol](../../optimizer_protocol.md), [manifest](manifest.json) and [raw logs](runs/).

Muon updates 96 hidden matrices. AdamW updates the embeddings, readout, biases and normalization parameters in the hybrid. The adaptive start uses the three-byte initializer. Both starts share a learning rate schedule within each optimizer. The adaptive AdamW peak is 150 times the value in the [wide pilot](../wide/README.md).

![Time and test quality across the four configurations](comparison.svg)

## Results

Each row summarizes two seeds. Time includes initialization, starting weight hashes, optimization and validation. We report median time, mean quality and maximum MLX peak allocation. Lower bits per byte (BPB) and higher next-byte accuracy are better.

| Split | Configuration | Seconds | Valid BPB | Test BPB | Test accuracy | Peak GiB |
|---|---|---:|---:|---:|---:|---:|
| A | Random + AdamW | 12.32 | 6.0892 | 6.0544 | 10.17% | 7.25 |
| A | AdaptiveLM + AdamW | 11.86 | 30.4956 | 29.1009 | 4.01% | 7.25 |
| A | Random + Muon | 18.54 | 5.4320 | 5.4640 | 16.22% | 6.83 |
| A | AdaptiveLM + Muon | 17.80 | 4.8511 | 5.2540 | 47.01% | 6.83 |
| B | Random + AdamW | 12.62 | 6.1839 | 6.1762 | 5.28% | 7.25 |
| B | AdaptiveLM + AdamW | 12.66 | 31.1184 | 30.5300 | 4.69% | 7.25 |
| B | Random + Muon | 19.14 | 5.4355 | 5.3876 | 16.52% | 6.83 |
| B | AdaptiveLM + Muon | 18.73 | 5.8406 | 5.3463 | 44.75% | 6.83 |

## Change one factor

Differences compare the named change to its counterpart. Negative BPB and positive accuracy changes favor the named change. A paired time ratio below one means it finished sooner. These are fixed-budget comparisons. They do not measure convergence time.

| Split | Change | Test BPB change | Accuracy change (pp) | Time ratio |
|---|---|---:|---:|---:|
| A | Adaptive start with AdamW | +23.0465 | -6.16 | 0.969× |
| A | Adaptive start with Muon | -0.2100 | +30.80 | 0.960× |
| A | Muon with random start | -0.5904 | +6.04 | 1.515× |
| A | Muon with adaptive start | -23.8469 | +43.00 | 1.501× |
| B | Adaptive start with AdamW | +24.3538 | -0.58 | 1.004× |
| B | Adaptive start with Muon | -0.0413 | +28.23 | 0.980× |
| B | Muon with random start | -0.7886 | +11.24 | 1.518× |
| B | Muon with adaptive start | -25.1838 | +40.06 | 1.480× |

## Per-seed scores

| Seed | Configuration | Seconds | Test BPB | Test accuracy |
|---:|---|---:|---:|---:|
| 751 | Random + AdamW | 10.918 | 6.1435 | 5.50% |
| 751 | AdaptiveLM + AdamW | 11.180 | 26.1919 | 4.24% |
| 751 | Random + Muon | 17.497 | 5.4568 | 16.12% |
| 751 | AdaptiveLM + Muon | 16.880 | 5.1519 | 47.08% |
| 752 | Random + AdamW | 13.724 | 5.9654 | 14.85% |
| 752 | AdaptiveLM + AdamW | 12.546 | 32.0099 | 3.78% |
| 752 | Random + Muon | 19.593 | 5.4712 | 16.31% |
| 752 | AdaptiveLM + Muon | 18.720 | 5.3561 | 46.94% |
| 761 | Random + AdamW | 12.401 | 6.2373 | 4.94% |
| 761 | AdaptiveLM + AdamW | 12.836 | 32.8850 | 5.15% |
| 761 | Random + Muon | 19.938 | 5.4266 | 16.43% |
| 761 | AdaptiveLM + Muon | 18.809 | 5.3119 | 45.38% |
| 762 | Random + AdamW | 12.843 | 6.1150 | 5.62% |
| 762 | AdaptiveLM + AdamW | 12.486 | 28.1751 | 4.24% |
| 762 | Random + Muon | 18.343 | 5.3486 | 16.61% |
| 762 | AdaptiveLM + Muon | 18.652 | 5.3807 | 44.12% |
