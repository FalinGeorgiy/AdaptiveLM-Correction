# Progressive growth on Tesla T4

The [study plan](../../growth_protocol.md) fixes the main comparison before testing C. All methods use eight AdamW updates and finish at 113,849,856 parameters. The grow methods take seven updates at 1,268,736 parameters, expand the learned weights and take one update at full width. See the [manifest](manifest.json), [24 logs](runs/), [quality controls](controls.json) and [implementation](../../growth_train.py).

![Time to fit and both test metrics on each split](comparison.svg)

## Time and quality

Each split has two seeds in opposite treatment orders. Times are medians, scores are means and memory is the maximum MLX peak allocation. A ratio above one means the candidate was faster than wide. We calculate each ratio within a seed before taking the median. A strict win requires lower elapsed time, no higher validation or test bits per byte (BPB) and no lower test accuracy. All comparisons use unrounded scores.

| Split | Mode | Seconds | Ratio | Wins | Valid BPB | Test BPB | Test accuracy | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | wide | 10.481 | — | — | 2.8256 | 3.0654 | 51.16% | 7.25 |
| A | wide-auto | 11.056 | 0.95× | 0/2 | 2.8073 | 3.0296 | 51.14% | 7.25 |
| A | grow | 4.006 | 2.61× | 2/2 | 2.8072 | 3.0290 | 51.33% | 7.25 |
| A | grow-auto | 4.072 | 2.57× | 1/2 | 2.8073 | 3.0309 | 51.17% | 7.23 |
| B | wide | 10.560 | — | — | 3.6275 | 3.2182 | 47.81% | 7.25 |
| B | wide-auto | 11.060 | 0.96× | 0/2 | 3.5308 | 3.1497 | 47.94% | 7.25 |
| B | grow | 4.066 | 2.60× | 1/2 | 3.5380 | 3.1516 | 47.81% | 7.25 |
| B | grow-auto | 4.445 | 2.38× | 1/2 | 3.5344 | 3.1514 | 47.95% | 7.23 |
| C | wide | 11.145 | — | — | 3.3953 | 3.1397 | 49.77% | 7.25 |
| C | wide-auto | 11.356 | 0.98× | 0/2 | 3.3144 | 3.0780 | 50.21% | 7.25 |
| C | grow | 4.042 | 2.76× | 1/2 | 3.3160 | 3.0777 | 49.90% | 7.25 |
| C | grow-auto | 4.225 | 2.64× | 2/2 | 3.3172 | 3.0795 | 50.43% | 7.23 |

## How much does width buy?

These untimed references use the same test rows. Compact takes all eight steps on the smaller network with seed 790. Table looks up the smoothed training distribution directly. Neither returns a wide model.

| Projects | Table BPB | Table accuracy | Compact BPB | Compact accuracy |
|---|---:|---:|---:|---:|
| Lua / fmt A | 3.0242 | 51.29% | 3.0317 | 51.14% |
| Lua / fmt B | 3.1419 | 48.30% | 3.1514 | 48.07% |
| zlib / GoogleTest | 3.0785 | 50.46% | 3.0785 | 50.51% |

## Rate sensitivity

Within each architecture schedule, subtract the fixed rate result from the automatic result. Negative BPB and positive accuracy changes favor calibration. Times include the training probes.

| Split | Schedule | Time change (s) | Test BPB change | Accuracy change (pp) |
|---|---|---:|---:|---:|
| A | wide | +0.575 | -0.03580 | -0.015 |
| A | grow | +0.066 | +0.00186 | -0.165 |
| B | wide | +0.500 | -0.06850 | +0.128 |
| B | grow | +0.379 | -0.00025 | +0.134 |
| C | wide | +0.211 | -0.06162 | +0.433 |
| C | grow | +0.182 | +0.00185 | +0.534 |

## Individual pairs

Rates are peak values in stage order, before global cosine decay. The switch time and maximum absolute logit difference include a check on two training sequences. Every new block must have a nonzero feed-forward output matrix after the final step. Every saved model is reloaded and scored before logging.

| Seed | Method | Time (s) | Switch (s) | Logit gap | Peak rates | Valid BPB | Test BPB | Accuracy | Ratio | Missed checks |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| 791 | wide | 9.614 | 0.000 | — | 2e-6 | 2.8269 | 3.0656 | 51.19% | — | Reference |
| 791 | wide-auto | 10.424 | 0.000 | — | 3.29e-08 | 2.8081 | 3.0301 | 51.31% | 0.92× | time |
| 791 | grow | 3.774 | 0.118 | 6.68e-05 | 2e-6 | 2.8079 | 3.0273 | 51.21% | 2.55× | None |
| 791 | grow-auto | 3.898 | 0.126 | 1.13e-04 | 1.96e-06 / 4.04e-08 | 2.8073 | 3.0308 | 51.25% | 2.47× | None |
| 792 | wide | 11.348 | 0.000 | — | 2e-6 | 2.8243 | 3.0652 | 51.12% | — | Reference |
| 792 | wide-auto | 11.687 | 0.000 | — | 4.04e-08 | 2.8064 | 3.0291 | 50.97% | 0.97× | time, accuracy |
| 792 | grow | 4.237 | 0.148 | 9.54e-05 | 2e-6 | 2.8065 | 3.0307 | 51.45% | 2.68× | None |
| 792 | grow-auto | 4.246 | 0.129 | 7.72e-05 | 1.62e-06 / 4.03e-08 | 2.8073 | 3.0309 | 51.09% | 2.67× | accuracy |
| 801 | wide | 10.149 | 0.000 | — | 2e-6 | 3.6261 | 3.2010 | 48.25% | — | Reference |
| 801 | wide-auto | 10.206 | 0.000 | — | 4.84e-08 | 3.5304 | 3.1495 | 47.85% | 0.99× | time, accuracy |
| 801 | grow | 3.985 | 0.121 | 8.56e-05 | 2e-6 | 3.5370 | 3.1516 | 47.82% | 2.55× | accuracy |
| 801 | grow-auto | 4.202 | 0.123 | 8.58e-05 | 1.92e-06 / 4.98e-08 | 3.5346 | 3.1515 | 47.88% | 2.42× | accuracy |
| 802 | wide | 10.972 | 0.000 | — | 2e-6 | 3.6290 | 3.2354 | 47.36% | — | Reference |
| 802 | wide-auto | 11.915 | 0.000 | — | 3.24e-08 | 3.5313 | 3.1499 | 48.02% | 0.92× | time |
| 802 | grow | 4.146 | 0.122 | 7.82e-05 | 2e-6 | 3.5390 | 3.1516 | 47.81% | 2.65× | None |
| 802 | grow-auto | 4.688 | 0.123 | 1.08e-04 | 1.68e-06 / 4.54e-08 | 3.5342 | 3.1512 | 48.02% | 2.34× | None |
| 811 | wide | 11.078 | 0.000 | — | 2e-6 | 3.3976 | 3.1402 | 49.76% | — | Reference |
| 811 | wide-auto | 11.265 | 0.000 | — | 3.25e-08 | 3.3146 | 3.0773 | 50.03% | 0.98× | time |
| 811 | grow | 4.018 | 0.122 | 1.13e-04 | 2e-6 | 3.3174 | 3.0786 | 50.04% | 2.76× | None |
| 811 | grow-auto | 4.125 | 0.118 | 7.44e-05 | 1.18e-06 / 4.04e-08 | 3.3169 | 3.0789 | 50.37% | 2.69× | None |
| 812 | wide | 11.212 | 0.000 | — | 2e-6 | 3.3930 | 3.1392 | 49.79% | — | Reference |
| 812 | wide-auto | 11.446 | 0.000 | — | 4.5e-08 | 3.3142 | 3.0788 | 50.38% | 0.98× | time |
| 812 | grow | 4.066 | 0.122 | 8.20e-05 | 2e-6 | 3.3146 | 3.0768 | 49.76% | 2.76× | accuracy |
| 812 | grow-auto | 4.324 | 0.128 | 1.11e-04 | 2.26e-06 / 5.25e-08 | 3.3174 | 3.0802 | 50.49% | 2.59× | None |

A and B were used during development. C fits separate training files from two new projects. The timing excludes shared corpus preparation, test evaluation and checkpoint I/O. It includes weight construction, the switch, rate probes and validation. Two seeds on short runs cannot establish convergence or large-scale cost savings.
