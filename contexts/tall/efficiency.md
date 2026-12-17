# What the controller changed

These exploratory diagnostics use the same paired runs. The [registered pass criteria](README.md) remain unchanged.

## One fixed recipe across all three seeds

For each tolerance, require one fixed depth to stay within the tolerance of the best fixed accuracy on every seed. Among eligible depths choose the one with the shortest median pass. This removes per-seed switching. It still selects on the observed development runs and needs fresh confirmation.

| Allowed loss (pp) | Depth | Pass s | Worst loss (pp) | Median fixed / gradient |
|---:|---:|---:|---:|---:|
| 0 | 24 | 393.918 | 0.000 | 3.867× |
| 0.5 | 24 | 393.918 | 0.000 | 3.867× |
| 1 | 12 | 209.427 | 0.855 | 2.060× |
| 1.5 | 12 | 209.427 | 0.855 | 2.060× |
| 2 | 8 | 149.307 | 1.534 | 1.476× |

Fixed depths with shorter time, higher accuracy and lower BPB than **grad** on every seed — 2, 3, 4.

Fixed depths with shorter time, higher accuracy and lower BPB than **prefix** on every seed — 2, 3, 4.

## Choice of second block

Block 1 is mandatory. The other block is chosen after each full pulse. Selection counts refer to periods. Exposure counts refer to actual sparse steps, since the last sparse interval is shorter. The logs record one score per block after each pulse. This association cannot establish why a block won or what another choice would have achieved.

| Seed | Most selected block (one-based) | Periods out of 48 | Steps out of 11,392 | Distinct choices | Switches out of 47 |
|---:|---:|---:|---:|---:|---:|
| 137873 | 23 | 40 | 9,600 | 5 | 6 |
| 539261 | 2 | 38 | 9,120 | 11 | 14 |
| 947851 | 24 | 40 | 9,600 | 9 | 9 |

## Development changes around switches

Compare consecutive scores after each period. The first period has no previous choice. The last period includes an extra 128 full updates. Both are excluded. This leaves 46 changes per seed. The paired difference subtracts the change in prefix accuracy over the same steps. Changes are measured in percentage points. The last columns describe the largest accuracy decline in each group and the score increase of the newly selected block over the previous block in that pulse.

| Seed | Second block | Periods | Median Δ accuracy | Median Δ vs prefix | Median Δ BPB | Minimum Δ accuracy | End step | Blocks | Score gap |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 137873 | Keep | 41 | +0.358 | +0.096 | -0.0124 | -0.227 | 7,936 | 23 → 23 | 0.000000 |
| 137873 | Switch | 5 | -1.325 | -1.462 | +0.0547 | -6.335 | 10,240 | 23 → 12 | 0.000111 |
| 539261 | Keep | 33 | +0.327 | +0.000 | -0.0150 | -0.034 | 5,632 | 2 → 2 | 0.000000 |
| 539261 | Switch | 13 | +0.171 | +0.063 | -0.0058 | -5.109 | 7,936 | 2 → 15 | 0.000370 |
| 947851 | Keep | 38 | +0.346 | +0.052 | -0.0134 | -0.266 | 5,632 | 24 → 24 | 0.000000 |
| 947851 | Switch | 8 | +0.063 | +0.005 | -0.0012 | -5.260 | 10,240 | 24 → 12 | 0.001371 |

These adjacent changes are dependent, and the decision to switch depends on the state of training. Prefix follows a different trajectory. A causal comparison would branch from the same model, optimizer and data position after the same pulse and replay the next 240 updates with and without the switch.

## Compute and time

The training estimate uses F = 6 B L [N d V + H (12 d² + a d)] with B = 64 rows, L = 128 targets, N = 12,288 updates, width d = 320 and vocabulary V = 4,096. H sums the actual number of blocks used over all training steps. The first term covers the output projection. The block term covers attention and feed-forward projections plus two attention products. Use a = L + 1 for triangular attention and a = 2L for square attention. Six counts one forward and two backward matrix multiplies at two operations per multiply-add.

These are analytical training estimates in units of 10¹⁵ operations. They omit lookups, normalization, activation, softmax, optimizer, routing and evaluation work. They are separate from hardware counters and billed time.

| Arm | Mean active blocks | Triangular PFLOPs | Square PFLOPs | Update s | Export s | Other s | Pass s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000 | 1.559 | 1.583 | 43.107 | 0.551 | 1.181 | 44.742 |
| 2 | 2.0000 | 2.326 | 2.375 | 56.296 | 0.720 | 1.723 | 58.722 |
| 3 | 3.0000 | 3.093 | 3.167 | 69.372 | 1.034 | 2.482 | 72.694 |
| 4 | 4.0000 | 3.860 | 3.958 | 86.088 | 1.201 | 3.019 | 90.164 |
| 6 | 6.0000 | 5.394 | 5.542 | 112.345 | 1.762 | 4.507 | 118.385 |
| 8 | 8.0000 | 6.928 | 7.125 | 141.905 | 2.030 | 5.447 | 149.307 |
| 12 | 12.0000 | 9.997 | 10.291 | 198.757 | 3.044 | 8.118 | 209.427 |
| 24 | 24.0000 | 19.202 | 19.791 | 373.062 | 5.618 | 15.495 | 393.918 |
| prefix | 3.6042 | 3.556 | 3.645 | 79.059 | 5.907 | 16.031 | 100.997 |
| grad | 3.6042 | 3.556 | 3.645 | 80.733 | 5.474 | 15.761 | 101.967 |

Update time includes graph capture, switches and gradient selection. Export time includes AdamW checks, hashing, writing, clearing, reloading, bitwise comparison and rescoring. Other time includes setup and the 48 regular development evaluations. Each column uses its own median so the displayed components can differ slightly from the median total. All clocks omit the shared dataset build and disposable warm-up.

[Depth crossovers](depth.md) · [Hardware charges](hardware.md) · [Recorded choices](long-routes.csv)
