# 100,663,296 code tokens per arm

**Threefold pass test against all 24 layers** · gradient 0/3, prefix 0/3. **Strict wins over the fastest qualifying fixed depth** · gradient 0/3, prefix 0/3. The registered decision requires all three paired seeds. Each comparison includes the entire pass through the eighth verified export.

All measurements used NVIDIA RTX 6000 Ada Generation. The full model contains 32,223,360 parameters. AdamW, CUDA Graphs, 12,288 updates at 8,192 targets per step. Shared initial state and batch order within each seed. The gradient policy uses block one plus one chosen block. The prefix policy uses the first two blocks. Both train all blocks on the same 896 steps and score the full network. Compact controls retain only their active layers.

Time and scores are medians. Ratios divide reference time by candidate time within each seed before taking the median. A ratio above one means the candidate took less time. The worst loss is relative to the most accurate fixed depth per seed. Eligibility uses a two-point allowance with no separate BPB filter. Peak is PyTorch allocated memory, including the shared GPU base.

| Arm | Parameters | Pass s | Updates s | Accuracy | BPB | Worst loss (pp) | Eligible | Peak GiB | vs 24 | vs fastest eligible fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,894,720 | 44.742 | 43.107 | 59.269% | 1.67095 | +15.011 | 0/3 | 1.47 | 8.804× | 2.870× |
| 2 | 5,126,400 | 58.722 | 56.296 | 69.350% | 1.27508 | +4.632 | 0/3 | 1.57 | 6.708× | 2.122× |
| 3 | 6,358,080 | 72.694 | 69.372 | 70.481% | 1.21915 | +3.527 | 0/3 | 1.67 | 5.419× | 1.671× |
| 4 | 7,589,760 | 90.164 | 86.088 | 71.141% | 1.18764 | +2.838 | 0/3 | 1.78 | 4.369× | 1.444× |
| 6 | 10,053,120 | 118.385 | 112.345 | 71.986% | 1.15247 | +2.013 | 2/3 | 1.99 | 3.333× | 1.000× |
| 8 | 12,516,480 | 149.307 | 141.905 | 72.431% | 1.12977 | +1.534 | 3/3 | 2.20 | 2.638× | 0.792× |
| 12 | 17,443,200 | 209.427 | 198.757 | 73.098% | 1.10039 | +0.855 | 3/3 | 2.61 | 1.881× | 0.564× |
| 24 | 32,223,360 | 393.918 | 373.062 | 73.836% | 1.06492 | +0.000 | 3/3 | 3.86 | 1.000× | 0.300× |
| prefix | 32,223,360 | 100.997 | 79.059 | 69.109% | 1.28591 | +4.856 | 0/3 | 3.86 | 3.946× | 1.201× |
| grad | 32,223,360 | 101.967 | 80.733 | 67.574% | 1.34727 | +6.319 | 0/3 | 3.86 | 3.867× | 1.208× |

![Curves and masks](long.svg)

## Prespecified tests by seed

The first rule requires at least 3× and no more than 2 percentage points of accuracy loss relative to full depth. The strict test compares accuracy with the most accurate fixed depth and time with the fastest eligible fixed depth. Negative loss means the candidate scored higher. The reference selected using each seed is an oracle comparator.

| Seed | Candidate | Full / candidate | Loss vs full (pp) | 3× rule | Most accurate fixed | Loss vs best (pp) | Fastest eligible fixed | Fixed / candidate | Strict win |
|---:|---|---:|---:|---|---:|---:|---:|---:|---|
| 137873 | grad | 4.1615× | +6.261 | False | 24 | +6.261 | 6 | 1.2077× | False |
| 137873 | prefix | 4.1394× | +4.807 | False | 24 | +4.807 | 6 | 1.2013× | False |
| 539261 | grad | 3.8666× | +5.749 | False | 24 | +5.749 | 8 | 1.4762× | False |
| 539261 | prefix | 3.8606× | +4.856 | False | 24 | +4.856 | 8 | 1.4739× | False |
| 947851 | grad | 3.8632× | +6.319 | False | 24 | +6.319 | 6 | 1.1592× | False |
| 947851 | prefix | 3.9461× | +4.628 | False | 24 | +4.628 | 6 | 1.1841× | False |

## Time to the joint target

Require at least 55% next-token accuracy and at most 1.65 bits per source byte on the same saved, reloaded and rescored checkpoint. Check every 1,536 updates (12,582,912 tokens). The first observed hit is an upper bound on the time of any unobserved earlier crossing. Misses have no time ratio. No extrapolation beyond the last point.

| Seed | Earliest fixed hit | Fixed s | Full s | Grad s | Prefix s | Full / grad | Fixed / grad |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 137873 | 3 | 10.053 | 57.471 | 39.571 | 27.268 | 1.452× | 0.254× |
| 539261 | 3 | 9.277 | 48.936 | 24.933 | 25.124 | 1.963× | 0.372× |
| 947851 | 3 | 9.261 | 49.526 | 24.971 | 24.650 | 1.983× | 0.371× |

## Does choosing blocks help?

Deltas are gradient minus reference. Ratios are reference time divided by gradient time. Descriptive 95% Student intervals on log ratios use the three paired runs. These are small-sample estimates with no multiplicity correction. Each seed supplies one paired observation.

| Reference | Median ratio | Geometric ratio [95% interval] | Median Δ accuracy (pp) | Median Δ BPB | Grad faster |
|---|---:|---:|---:|---:|---:|
| prefix | 1.002× | 0.995 [0.960, 1.031] | -1.454 | +0.05984 | 2/3 |
| best | 1.208× | 1.274 [0.924, 1.757] | -4.431 | +0.19480 | 3/3 |
| 1 | 0.439× | 0.434 [0.406, 0.463] | +8.305 | -0.32242 | 0/3 |
| 2 | 0.576× | 0.574 [0.563, 0.586] | -1.630 | +0.07013 | 0/3 |
| 3 | 0.721× | 0.719 [0.706, 0.732] | -2.907 | +0.12938 | 0/3 |
| 4 | 0.884× | 0.869 [0.800, 0.944] | -3.619 | +0.15635 | 0/3 |
| 6 | 1.174× | 1.180 [1.120, 1.243] | -4.431 | +0.19480 | 3/3 |
| 8 | 1.476× | 1.493 [1.396, 1.598] | -4.887 | +0.21750 | 3/3 |
| 12 | 2.060× | 2.098 [1.926, 2.287] | -5.514 | +0.24587 | 3/3 |
| 24 | 3.867× | 3.961 [3.563, 4.405] | -6.261 | +0.28109 | 3/3 |

## Dataset

Each run uses 786,432 distinct training target windows and 1,024 development windows, with 128 target tokens each. The training targets decode to 138,907,448 bytes and development to 177,426 bytes. The sample contains equal C and C++ token counts and no padding or repeated target windows within a pass. Hash-based deduplication removed 19,813 duplicate windows before sampling. Similar fragments may still occur. All seeds use the same windows.

| Project | Training rows | Development rows |
|---|---:|---:|
| FFmpeg | 174,138 | 204 |
| PostgreSQL | 138,642 | 180 |
| Godot | 110,460 | 195 |
| Blender | 228,889 | 239 |
| OpenCV | 53,867 | 78 |
| PHP | 80,436 | 128 |

## All outcomes in run order

### Seed 137873

[Log](137873.log) · [Job](137873.json) · 5 different sparse routes · 6 changes across 48 periods.

| Arm | Pass s | BPB | Accuracy | Eligible | Verified hit s |
|---|---:|---:|---:|---|---:|
| 4 | 91.866 | 1.184768 | 71.194% | False | 11.422 |
| grad | 109.853 | 1.348531 | 67.574% | False | 39.571 |
| 2 | 62.532 | 1.278401 | 69.204% | False | 15.668 |
| 8 | 169.207 | 1.127296 | 72.488% | True | 21.355 |
| 24 | 457.152 | 1.064329 | 73.836% | True | 57.471 |
| prefix | 110.439 | 1.288696 | 69.028% | False | 27.268 |
| 1 | 46.232 | 1.670954 | 59.269% | False | Miss |
| 6 | 132.668 | 1.149229 | 72.005% | True | 16.675 |
| 3 | 79.409 | 1.219147 | 70.481% | False | 10.053 |
| 12 | 239.890 | 1.098248 | 73.088% | True | 30.403 |

### Seed 539261

[Log](539261.log) · [Job](539261.json) · 11 different sparse routes · 14 changes across 48 periods.

| Arm | Pass s | BPB | Accuracy | Eligible | Verified hit s |
|---|---:|---:|---:|---|---:|
| 12 | 207.735 | 1.100385 | 73.109% | True | 26.087 |
| 3 | 72.694 | 1.221900 | 70.438% | False | 9.277 |
| 6 | 118.385 | 1.154015 | 71.951% | False | 15.016 |
| 1 | 44.591 | 1.691065 | 58.954% | False | Miss |
| prefix | 100.997 | 1.285914 | 69.109% | False | 25.124 |
| 24 | 389.911 | 1.064917 | 73.965% | True | 48.936 |
| 8 | 148.865 | 1.130153 | 72.431% | True | 18.920 |
| 2 | 58.326 | 1.275080 | 69.350% | False | 14.622 |
| grad | 100.841 | 1.321635 | 68.216% | False | 24.933 |
| 4 | 89.509 | 1.187636 | 71.127% | False | 11.268 |

### Seed 947851

[Log](947851.log) · [Job](947851.json) · 9 different sparse routes · 9 changes across 48 periods.

| Arm | Pass s | BPB | Accuracy | Eligible | Verified hit s |
|---|---:|---:|---:|---|---:|
| prefix | 99.825 | 1.284622 | 69.190% | False | 24.650 |
| 12 | 209.427 | 1.101402 | 73.098% | True | 26.351 |
| 3 | 72.694 | 1.213698 | 70.697% | False | 9.261 |
| 1 | 44.742 | 1.667893 | 59.515% | False | Miss |
| grad | 101.967 | 1.347268 | 67.500% | False | 24.971 |
| 6 | 118.198 | 1.152467 | 71.986% | True | 14.944 |
| 4 | 90.164 | 1.190914 | 71.141% | False | 11.423 |
| 24 | 393.918 | 1.066177 | 73.818% | True | 49.526 |
| 8 | 149.307 | 1.129769 | 72.386% | True | 18.856 |
| 2 | 58.722 | 1.272558 | 69.369% | False | 14.799 |

Training service cost USD 1.271213 before promotions. [Hardware screen and total charges](hardware.md). Shared data preparation and warm-up are excluded from pass clocks. This is a fixed budget on development data, with shared settings across compact and full variants. It does not establish convergence or the quality of generated programs.

[Six-point sensitivity analysis](tolerance.md) · [Compute and selection](efficiency.md) · [Depth comparisons](depth.md) · [Protocol](../../tall_protocol.md) · [Training](../../tall_train.py) · [Every score](long.csv) · [Routing decisions](long-routes.csv)
