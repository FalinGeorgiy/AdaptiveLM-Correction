# Growth versus five fixed prefixes

**Primary rule met in 0/4 seeds.** Overall screen did not pass. The candidate activates the last four blocks after update 2,048. A win requires both models to reach ≤ 1.65 BPB and ≥ 69% accuracy together, a strictly earlier verified candidate checkpoint and no loss on either final metric relative to the fastest qualifying fixed depth.

These are fresh paired seeds on previously used development data. All six arms within a seed share the same starting weights, 6,144 balanced batches, early initialization scheme and device. The eight-block prefix and growth arm must agree on every score through update 2,048 and on the weight hash just before activation. One time ratio per seed is possible only when both sides hit. No replacement of misses.

| Seed | Fastest qualifying fixed | Fixed ready s | Growth ready s | Time ratio | Growth pass s | Win |
|---:|---|---:|---:|---:|---:|---|
| 118043 | 12 | 55.427 | miss | — | 52.129 | False |
| 296117 | 12 | 53.710 | miss | — | 50.965 | False |
| 637871 | none | miss | miss | — | 52.451 | False |
| 859769 | 12 | 54.141 | miss | — | 50.449 | False |

The fixed comparator is selected retrospectively per seed. Its time is a strong empirical reference. It is not a single deployable model. The same recipe was used at all depths and the study does not optimize the fixed baselines independently. Fixed prefixes retain the resident weights of all twelve blocks when saved.

## BPB by wall clock

![Stepwise development curves by seed](prefix.svg)

Every check uses its own elapsed time. The common-support calculation uses the last available observation until the next check and ends at the earlier final observation. Final export is included in pass times above and excluded from curve endpoints. For the all-fixed reference, take the lowest BPB across five prefixes at each time. This can switch models without cost. Report the duration for which each depth supplies the reference.

| Seed | Common span s | Mean growth minus best BPB | Leading depth and seconds |
|---:|---:|---:|---|
| 118043 | 19.586 | 0.23048 | 4 (19.59) |
| 296117 | 19.719 | 0.17869 | 4 (19.58), 6 (0.14) |
| 637871 | 19.964 | 0.21396 | 4 (19.96) |
| 859769 | 19.651 | 0.19699 | 4 (19.65) |

### After activation, by fixed competitor

Each cell reports the time-weighted mean BPB difference and the seconds observed in common from the first check at twelve active blocks. Positive values favor the fixed model. A dash means no common time was observed. The intervals differ between columns.

| Seed | vs 4 | vs 6 | vs 8 | vs 10 | vs 12 |
|---:|---:|---:|---:|---:|---:|
| 118043 | +0.12188 (6.10 s) | +0.08665 (14.66 s) | +0.04242 (23.85 s) | +0.01296 (31.35 s) | -0.00359 (35.64 s) |
| 296117 | +0.10945 (6.45 s) | +0.07890 (14.08 s) | +0.04503 (23.28 s) | +0.03039 (31.30 s) | -0.00550 (34.99 s) |
| 637871 | +0.10830 (6.28 s) | +0.07019 (14.47 s) | +0.04615 (23.63 s) | +0.01750 (31.70 s) | -0.01392 (35.79 s) |
| 859769 | +0.09437 (6.62 s) | +0.07670 (14.51 s) | +0.03542 (23.60 s) | +0.00607 (31.29 s) | -0.02519 (34.66 s) |

## Equal updates, development endpoints

| Arm | Median pass s | Median BPB | Median accuracy | Joint hits |
|---|---:|---:|---:|---:|
| 4 | 22.480 | 1.749182 | 66.675% | 0/4 |
| 6 | 30.692 | 1.700065 | 67.688% | 0/4 |
| 8 | 39.836 | 1.662622 | 68.315% | 0/4 |
| 10 | 47.547 | 1.647246 | 68.681% | 0/4 |
| 12 | 56.881 | 1.626702 | 68.968% | 3/4 |
| 8to12 | 51.547 | 1.657947 | 68.411% | 0/4 |


## Paired development differences

Growth minus fixed at 6,144 updates. Mean paired differences with descriptive 95% Student intervals over four seeds. Pass ratios divide fixed time by growth time and use geometric means and log-scale intervals. These exploratory intervals are unstable at this sample size. No multiplicity adjustment, equivalence claim or time-to-quality interpretation.

| Reference | Pass ratio | Δ BPB | Δ accuracy (pp) | No worse on both |
|---:|---:|---:|---:|---:|
| 4 | 0.4382 [0.4306, 0.4458] | -0.0905 [-0.1073, -0.0736] | 1.6479 [1.2539, 2.0420] | 4/4 |
| 6 | 0.5950 [0.5873, 0.6028] | -0.0421 [-0.0625, -0.0218] | 0.6836 [0.4465, 0.9207] | 4/4 |
| 8 | 0.7730 [0.7641, 0.7821] | -0.0061 [-0.0099, -0.0024] | 0.0450 [-0.0603, 0.1503] | 3/4 |
| 10 | 0.9248 [0.9141, 0.9356] | 0.0125 [0.0023, 0.0228] | -0.3281 [-0.6998, 0.0437] | 0/4 |
| 12 | 1.1063 [1.0848, 1.1282] | 0.0325 [0.0223, 0.0428] | -0.5913 [-0.8285, -0.3541] | 0/4 |

## All outcomes in run order

| Seed | Arm | Pass s | First joint step | Ready s | Final BPB | Accuracy | Peak MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| [118043](prefix-118043.log) | 4 | 22.559 | — | miss | 1.734817 | 66.956% | 551.3 |
| [118043](prefix-118043.log) | 10 | 47.829 | — | miss | 1.650994 | 68.457% | 721.2 |
| [118043](prefix-118043.log) | 8to12 | 52.129 | — | miss | 1.657968 | 68.475% | 777.9 |
| [118043](prefix-118043.log) | 8 | 40.324 | — | miss | 1.661728 | 68.378% | 664.6 |
| [118043](prefix-118043.log) | 12 | 57.973 | 5888 | 55.427 | 1.616509 | 69.153% | 777.9 |
| [118043](prefix-118043.log) | 6 | 31.142 | — | miss | 1.688260 | 67.740% | 608.0 |
| [296117](prefix-296117.log) | 6 | 30.039 | — | miss | 1.704558 | 67.654% | 608.0 |
| [296117](prefix-296117.log) | 12 | 56.147 | 5888 | 53.710 | 1.625762 | 69.061% | 777.9 |
| [296117](prefix-296117.log) | 8 | 39.240 | — | miss | 1.663516 | 68.558% | 664.6 |
| [296117](prefix-296117.log) | 8to12 | 50.965 | — | miss | 1.657926 | 68.515% | 777.9 |
| [296117](prefix-296117.log) | 10 | 47.265 | — | miss | 1.636256 | 68.967% | 721.2 |
| [296117](prefix-296117.log) | 4 | 22.402 | — | miss | 1.760616 | 66.577% | 551.3 |
| [637871](prefix-637871.log) | 12 | 57.174 | — | miss | 1.627642 | 68.750% | 777.9 |
| [637871](prefix-637871.log) | 8 | 40.279 | — | miss | 1.659705 | 68.253% | 664.6 |
| [637871](prefix-637871.log) | 6 | 31.095 | — | miss | 1.712015 | 67.722% | 608.0 |
| [637871](prefix-637871.log) | 4 | 22.892 | — | miss | 1.744898 | 66.592% | 551.3 |
| [637871](prefix-637871.log) | 10 | 48.326 | — | miss | 1.644569 | 68.829% | 721.2 |
| [637871](prefix-637871.log) | 8to12 | 52.451 | — | miss | 1.653916 | 68.347% | 777.9 |
| [859769](prefix-859769.log) | 8to12 | 50.449 | — | miss | 1.662065 | 68.137% | 777.9 |
| [859769](prefix-859769.log) | 10 | 47.066 | — | miss | 1.649924 | 68.533% | 721.2 |
| [859769](prefix-859769.log) | 4 | 22.401 | — | miss | 1.753466 | 66.757% | 551.3 |
| [859769](prefix-859769.log) | 6 | 30.290 | — | miss | 1.695573 | 67.624% | 608.0 |
| [859769](prefix-859769.log) | 8 | 39.393 | — | miss | 1.671502 | 68.106% | 664.6 |
| [859769](prefix-859769.log) | 12 | 56.589 | 5888 | 54.141 | 1.631901 | 68.875% | 777.9 |

Service cost USD 0.226494 before promotions. The four paired seeds share source data. Checks and bytes are not additional independent replicates. No held-out quality, statistical equivalence or scale claim.

[Separate two-point sensitivity analysis](tolerance.md) · [Prespecified design](../../prefix_protocol.md) · [Training](../../prefix_train.py) · [Clock intervals](prefix.csv) · [Repeatability](attention.md)
