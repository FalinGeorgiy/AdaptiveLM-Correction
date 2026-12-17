# Where the selective schedules spend time

This is an exploratory decomposition of the same runs. It adds no independent evidence. The registered pass criteria still apply.

## Match the number of training block calls

Using twelve blocks on one of every k updates and four otherwise averages 4 + 8/k blocks per update. Hence every8 matches fixed five and every4 matches fixed six in training block calls. The comparison does not match evaluation cost, kernel count, routing work, memory traffic or effective optimization steps for the upper layers. The upper eight blocks receive only one eighth or one quarter as many updates as the bottom four.

Entries are medians of within-seed differences, selective minus fixed. Faster counts compare complete pass time. Quality counts require at least as much accuracy and no higher BPB on the same seed. No tolerance applies to these two diagnostic columns.

| Study | Candidate | Fixed | Δ pass s | Δ accuracy (pp) | Δ BPB | Faster | At least as good on both metrics |
|---|---|---|---:|---:|---:|---:|---:|
| 1.40M | every8 | 5 | +1.365 | -0.409 | +0.02212 | 0/4 | 0/4 |
| 1.40M | every4 | 6 | +2.162 | -0.528 | +0.04173 | 0/4 | 0/4 |
| 297M | every8 | 5 | +1.899 | -0.394 | +0.02088 | 0/4 | 0/4 |
| 297M | every4 | 6 | +1.728 | -0.141 | +0.00729 | 0/4 | 0/4 |
| MoE study | Devery8 | D5 | +1.184 | -0.266 | +0.03506 | 0/4 | 1/4 |
| MoE study | Mevery8 | M5 | +3.183 | -0.572 | +0.03381 | 0/4 | 1/4 |

## Dense pass decomposition

Setup ends after transfer and the initial fingerprint. Updates include graph capture and switching. Other fit time includes evaluation, logging, AdamW verification and graph cleanup. Export covers saving, clearing model parameters, loading, hashing and scoring again. Columns are medians computed separately and need not add to the median total.

| Study | Arm | Active at evaluation | Setup s | Updates s | Other fit s | Export s | Pass s |
|---|---|---:|---:|---:|---:|---:|---:|
| small | 4 | 507,456 | 0.047 | 24.597 | 0.629 | 0.120 | 25.393 |
| small | 5 | 618,912 | 0.049 | 29.154 | 0.788 | 0.130 | 30.097 |
| small | 6 | 730,368 | 0.046 | 33.286 | 0.844 | 0.121 | 34.314 |
| small | 10 | 1,176,192 | 0.045 | 52.432 | 1.431 | 0.156 | 54.047 |
| small | 12 | 1,399,104 | 0.046 | 62.618 | 1.594 | 0.156 | 64.409 |
| small | freeze | 1,399,104 | 0.047 | 32.003 | 1.697 | 0.165 | 33.896 |
| small | every8 | 1,399,104 | 0.046 | 29.583 | 1.586 | 0.165 | 31.375 |
| small | every4 | 1,399,104 | 0.048 | 34.482 | 1.778 | 0.169 | 36.469 |
| tokens | 4 | 106,926,336 | 4.251 | 22.801 | 1.484 | 9.818 | 38.567 |
| tokens | 5 | 130,728,576 | 4.653 | 28.015 | 1.886 | 10.891 | 45.404 |
| tokens | 6 | 154,530,816 | 4.559 | 33.116 | 2.261 | 10.280 | 50.257 |
| tokens | 10 | 249,739,776 | 4.433 | 54.323 | 3.412 | 10.317 | 72.475 |
| tokens | 12 | 297,344,256 | 4.345 | 64.765 | 4.009 | 10.296 | 83.414 |
| tokens | freeze | 297,344,256 | 4.206 | 28.287 | 4.216 | 10.175 | 46.856 |
| tokens | every8 | 297,344,256 | 4.299 | 28.202 | 4.054 | 10.315 | 46.817 |
| tokens | every4 | 297,344,256 | 4.563 | 33.386 | 4.091 | 10.566 | 52.606 |

Active counts include embedding and vocabulary matrices. All prefixes store the full network. For example, the 297M every8 model uses the four-block path on 896 of 1,024 updates. Only 128 updates train all 297M parameters. This differs from a compact architecture and from training the complete network throughout.

## Required time reduction with unchanged endpoints

For a candidate pass T and fastest eligible fixed pass F, the fraction of total time that must be removed to tie is max(0, 1 − F/T). A strict win requires a little more when F ≤ T. These numbers assume the control stays unchanged. Reducing time alone cannot repair a missed accuracy floor. This is a threshold calculation, not a forecast of achievable gains.

| Study | Candidate | Median cut | Largest required cut |
|---|---|---:|---:|
| small | freeze | 11.81% | 25.59% |
| small | every8 | 4.45% | 19.22% |
| small | every4 | 17.77% | 31.34% |
| tokens | freeze | 18.47% | 20.40% |
| tokens | every8 | 17.78% | 21.92% |
| tokens | every4 | 26.19% | 26.84% |
| mixture | Mevery8 | 53.96% | 76.81% |

## Provider accounting

RTX A6000 charges before promotions were USD 0.298118 for the small dense study, 0.386189 for the code-token study, 0.044106 for the expert study and 0.008337 for the failed expert warm-ups. Total USD 0.736750. Allocation charges include shared overhead. The within-arm clocks exclude shared setup. No production training cost is inferred.

[Byte results](small.md) · [Code token results](tokens.md) · [Expert results](mixture.md)
