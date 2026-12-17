# Shared plus routed experts at small scale

**Primary successes 0/4.** Each seed must meet the accuracy floor and beat both fixed MoE-12 and the fastest eligible fixed model. A positive overall outcome requires all four.

D denotes a dense feed-forward network. M denotes one shared expert and one of four routed experts per token. Numbers denote fixed depth. The every8 variants train all twelve layers once every eight updates and four otherwise. They evaluate all twelve. The floor is the best fixed next-byte accuracy on each seed minus 2 percentage points. BPB is reported separately.

Four paired seeds, reversed and rotated order, one RTX A6000, deterministic CUDA Graphs, BF16, AdamW, 768 updates and 1,572,864 C/C++ byte targets per arm. Each arm uses the same stream per seed. The initialization hash must match within each family. Median pass times include model transfer, capture, routing, switching, development evaluation, checkpoint save, reload and rescoring. Shared startup, CPU setup and warm-up are excluded.

| Arm | Resident | Active at evaluation | Time s | BPB | Accuracy | Worst loss (pp) | Within 2 pp | Peak MiB | vs own 12 | vs fastest eligible fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D4 | 637,824 | 240,000 | 1.924 | 3.50641 | 35.603% | 2.728 | 1/4 | 106.1 | 2.464× | 1.935× |
| D5 | 637,824 | 289,728 | 2.263 | 3.51122 | 35.100% | 3.186 | 1/4 | 111.2 | 2.078× | 1.635× |
| D6 | 637,824 | 339,456 | 2.601 | 3.52229 | 34.828% | 3.845 | 1/4 | 116.2 | 1.823× | 1.441× |
| D10 | 637,824 | 538,368 | 3.987 | 3.54751 | 34.518% | 4.193 | 0/4 | 136.4 | 1.196× | 0.939× |
| D12 | 637,824 | 637,824 | 4.741 | 3.53557 | 34.390% | 4.910 | 0/4 | 146.5 | 1.000× | 0.783× |
| Devery8 | 637,824 | 637,824 | 3.483 | 3.53773 | 34.888% | 3.647 | 1/4 | 146.5 | 1.357× | 1.081× |
| M5 | 935,040 | 290,688 | 4.917 | 3.36995 | 37.929% | 0.543 | 4/4 | 122.8 | 2.246× | 0.762× |
| M6 | 935,040 | 340,608 | 5.830 | 3.40146 | 37.744% | 0.644 | 4/4 | 129.9 | 1.894× | 0.640× |
| M12 | 935,040 | 640,128 | 11.074 | 3.41835 | 36.414% | 2.301 | 3/4 | 172.7 | 1.000× | 0.340× |
| Mevery8 | 935,040 | 640,128 | 8.114 | 3.40376 | 37.370% | 1.489 | 4/4 | 172.8 | 1.369× | 0.460× |

Times, scores and peak allocations before export are medians. Ratios are medians of paired reference time divided by candidate time. Values above one mean a shorter pass. Active counts include the full embedding, output and one selected routed expert per block. On the four-layer updates D uses 240,000 parameters per token and M uses 240,768. All resident layers are saved. Different tokens can update different experts in the same batch.

![Verified pass by seed](mixture.svg)

## Paired comparisons

Differences are candidate minus reference. Ratios are geometric means with descriptive 95% Student intervals on log ratios across seeds. Four seeds in a single allocation cannot characterize variation across devices or datasets. Intervals are unstable and unadjusted for multiple comparisons.

| Candidate | Reference | Verified time ratio [95% interval] | Median Δ accuracy (pp) | Median Δ BPB |
|---|---|---:|---:|---:|
| Mevery8 | M12 | 1.367 [1.330, 1.405] | +1.027 | -0.02096 |
| Mevery8 | best | 0.408 [0.190, 0.876] | +0.012 | -0.00143 |
| Mevery8 | M5 | 0.608 [0.588, 0.629] | -0.572 | +0.03381 |
| Mevery8 | M6 | 0.720 [0.696, 0.745] | -0.374 | +0.01163 |
| Mevery8 | D5 | 0.282 [0.266, 0.298] | +2.257 | -0.11024 |
| Mevery8 | D6 | 0.321 [0.310, 0.333] | +2.249 | -0.11108 |
| Mevery8 | Devery8 | 0.428 [0.408, 0.448] | +2.190 | -0.12751 |
| M12 | D12 | 0.427 [0.415, 0.440] | +2.095 | -0.13206 |
| Devery8 | D12 | 1.365 [1.312, 1.421] | +0.797 | -0.00730 |
| Devery8 | best | 0.955 [0.439, 2.074] | -2.237 | +0.11999 |

The cross-family ratios include tile padding, packing, routing, logging and parameter differences. They do not isolate router time. Only final checkpoints were exported. The curves cannot verify time to a common quality or long-run pretraining speed.

## Per-seed hybrid decisions

| Seed | Floor | Fastest eligible fixed | Δ accuracy vs M12 (pp) | M12 / hybrid | Fastest / hybrid | Qualifies | Wins |
|---:|---:|---|---:|---:|---:|---|---|
| 135061 | 35.430% | D6 | +1.663 | 1.383× | 0.324× | True | False |
| 336353 | 36.239% | M5 | +1.019 | 1.340× | 0.596× | True | False |
| 531449 | 36.162% | M5 | +1.035 | 1.390× | 0.619× | True | False |
| 735781 | 36.474% | D4 | -1.166 | 1.355× | 0.232× | True | False |

## Token audit

Each token selects one expert. Stable packing leaves four extra tiles of 32 rows per block per update. These process padding or unused capacity with no dropped tokens. For each active block the four logged counts must sum to updates × 2,048 and the final router AdamW first moment must be nonzero. The [reference test](../../test_stream.py) also compares outputs and gradients against direct per-token evaluation. The counters alone cannot prove a one-to-one mapping.

| Arm | Assigned across blocks and seeds | Largest share, median | Largest share, max | Zero-load experts | Min router moment norm |
|---|---:|---:|---:|---:|---:|
| M5 | 31,457,280 | 37.68% | 59.43% | 0 | 0.001622 |
| M6 | 37,748,736 | 37.63% | 56.58% | 0 | 0.00207 |
| M12 | 75,497,472 | 38.49% | 56.19% | 0 | 0.001355 |
| Mevery8 | 31,457,280 | 34.86% | 71.22% | 0 | 0.0001995 |

## All endpoints in execution order

| Seed | Arm | Seconds | BPB | Accuracy | Loss (pp) | Peak MiB |
|---:|---|---:|---:|---:|---:|---:|
| 135061 | D5 | 2.347 | 3.52522 | 34.555% | 2.875 | 111.2 |
| 135061 | M12 | 10.941 | 3.41688 | 36.105% | 1.324 | 172.7 |
| 135061 | D4 | 1.930 | 3.51363 | 35.425% | 2.005 | 106.1 |
| 135061 | M6 | 5.817 | 3.42397 | 36.786% | 0.644 | 129.9 |
| 135061 | Devery8 | 3.489 | 3.51885 | 35.547% | 1.883 | 146.5 |
| 135061 | D10 | 3.948 | 3.55380 | 34.253% | 3.177 | 136.4 |
| 135061 | M5 | 4.898 | 3.39232 | 37.430% | 0.000 | 122.8 |
| 135061 | D6 | 2.567 | 3.48925 | 35.834% | 1.596 | 116.2 |
| 135061 | Mevery8 | 7.911 | 3.39087 | 37.769% | -0.339 | 172.8 |
| 135061 | D12 | 4.721 | 3.50131 | 35.217% | 2.213 | 146.5 |
| 336353 | D12 | 4.790 | 3.50039 | 35.437% | 2.802 | 146.5 |
| 336353 | Mevery8 | 8.216 | 3.41072 | 36.957% | 1.282 | 172.8 |
| 336353 | D6 | 2.562 | 3.53451 | 34.393% | 3.845 | 116.2 |
| 336353 | M5 | 4.900 | 3.37317 | 37.695% | 0.543 | 122.8 |
| 336353 | D10 | 3.992 | 3.51588 | 34.973% | 3.265 | 136.4 |
| 336353 | Devery8 | 3.385 | 3.53778 | 34.949% | 3.290 | 146.5 |
| 336353 | M6 | 5.843 | 3.36203 | 38.239% | 0.000 | 129.9 |
| 336353 | D4 | 1.930 | 3.49918 | 35.773% | 2.466 | 106.1 |
| 336353 | M12 | 11.011 | 3.42962 | 35.938% | 2.301 | 172.7 |
| 336353 | D5 | 2.252 | 3.49722 | 35.223% | 3.015 | 111.2 |
| 531449 | Devery8 | 3.478 | 3.56035 | 34.720% | 3.442 | 146.5 |
| 531449 | D10 | 4.016 | 3.57898 | 33.969% | 4.193 | 136.4 |
| 531449 | M5 | 4.962 | 3.36673 | 38.162% | 0.000 | 122.8 |
| 531449 | D6 | 2.637 | 3.55145 | 34.427% | 3.735 | 116.2 |
| 531449 | Mevery8 | 8.013 | 3.39680 | 37.756% | 0.406 | 172.8 |
| 531449 | D12 | 4.641 | 3.59950 | 33.420% | 4.742 | 146.5 |
| 531449 | D5 | 2.253 | 3.53078 | 34.976% | 3.186 | 111.2 |
| 531449 | M12 | 11.138 | 3.41982 | 36.722% | 1.440 | 172.7 |
| 531449 | D4 | 1.919 | 3.51960 | 35.434% | 2.728 | 106.1 |
| 531449 | M6 | 5.851 | 3.41986 | 37.546% | 0.616 | 129.9 |
| 735781 | M6 | 5.800 | 3.38307 | 37.943% | 0.531 | 129.9 |
| 735781 | D4 | 1.914 | 3.46231 | 36.554% | 1.920 | 106.1 |
| 735781 | M12 | 11.185 | 3.35346 | 38.150% | 0.323 | 172.7 |
| 735781 | D5 | 2.273 | 3.46825 | 36.508% | 1.965 | 111.2 |
| 735781 | D12 | 4.761 | 3.56983 | 33.563% | 4.910 | 146.5 |
| 735781 | Mevery8 | 8.252 | 3.42938 | 36.984% | 1.489 | 172.8 |
| 735781 | D6 | 2.635 | 3.51006 | 35.229% | 3.244 | 116.2 |
| 735781 | M5 | 4.934 | 3.35327 | 38.474% | 0.000 | 122.8 |
| 735781 | D10 | 3.982 | 3.54122 | 34.784% | 3.690 | 136.4 |
| 735781 | Devery8 | 3.500 | 3.53769 | 34.827% | 3.647 | 146.5 |

Provider cost USD 0.044106 for the scored run plus USD 0.008337 for failed warm-ups before promotions. [First failure](capture-failure.log) · [Second failure](capture-static-failure.log) · [Protocol and changes](../../moe_protocol.md)

[Job](mixture.json) · [Raw log](mixture.log) · [All checks](mixture.csv) · [Block loads](loads.csv) · [Training](../../moe_train.py)
