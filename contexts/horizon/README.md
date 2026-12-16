# Four-byte initialization and delayed expansion on D

**Joint interval criterion failed.** 0 of 4 seed pairs finished faster with no worse validation BPB, test BPB or test accuracy. The reference trains at 113,849,856 parameters throughout. The challenger takes 48 compact updates at 4,896,768 parameters, then 48 at full size.

![Mean validation loss against time and updates](comparison.svg)

## Validation screen

Seed 185701. Early losses can be better than the final checkpoint. The prespecified choice considers only middle and late.

| Arm | Start BPB | Minimum BPB (step) | Last three mean | Final BPB | Accuracy | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| wide | 2.74464 | 2.73731 (24) | 2.73945 | 2.73952 | 55.53% | 97.62 |
| late | 2.74464 | 2.74464 (0) | 2.76075 | 2.76056 | 55.44% | 25.61 |
| middle | 2.74464 | 2.74464 (0) | 2.75485 | 2.75483 | 55.58% | 61.64 |
| compact | 2.74464 | 2.74464 (0) | 2.76325 | 2.76375 | 55.33% | 6.52 |
| previous | 2.85267 | 2.84940 (24) | 2.85031 | 2.85038 | 51.75% | 115.76 |

The screen selected **middle**. Previous uses the earlier three-byte full-width recipe. Compact stays at 4,896,768 parameters. Neither control received a test score here.

## Complete schedules

Arithmetic means over four seeds. Lower bits per byte (BPB) is better. The Pareto comparison uses seconds, validation BPB, test BPB and test accuracy on these means. It ignores model size and statistical uncertainty.

| Arm | Seconds | Valid BPB | Valid acc. | Test BPB | Test acc. | Peak GiB | Approx. TFLOP | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| wide | 113.93 | 2.73894 | 55.599% | 2.82430 | 55.739% | 7.27 | 268.61 | yes |
| middle | 61.23 | 2.76865 | 55.418% | 2.85517 | 55.505% | 7.23 | 140.08 | yes |

### Did training itself improve validation loss?

Means across seeds at each step. The best common step minimizes mean validation BPB, including step zero. Changes are final minus initial. A positive change means training increased loss. Compact checkpoints are eligible in this diagnostic.

| Arm | Start BPB | Best step | Best mean BPB | Final BPB | Change | Final below start |
|---|---:|---:|---:|---:|---:|---:|
| wide | 2.74464 | 16 | 2.73814 | 2.73894 | -0.00570 | 4/4 |
| middle | 2.74464 | 0 | 2.74464 | 2.76865 | +0.02401 | 0/4 |

## Paired effects

Speed is wide seconds divided by middle seconds. Time saved is wide minus middle. Quality differences are middle minus wide. Accuracy changes are percentage points (pp) or relative percent. Confidence limits use four paired differences, Student t with three degrees of freedom and all 256 ordered paired bootstrap resamples. Speed uses the log scale.

| Measure | Estimate | Paired 95% t interval | Bootstrap 95% | Sample SD |
|---|---:|---:|---:|---:|
| Speed (×, SD on log scale) | 1.86053 | [1.83313, 1.88833] | [1.84462, 1.87263] | 0.00932 |
| Seconds saved | 52.69146 | [51.57246, 53.81046] | [52.05649, 53.25657] | 0.70323 |
| Validation BPB | 0.02970 | [0.01753, 0.04188] | [0.02213, 0.03445] | 0.00765 |
| Test BPB | 0.03087 | [0.01828, 0.04345] | [0.02299, 0.03593] | 0.00791 |
| Validation accuracy (pp) | -0.18107 | [-0.32189, -0.04026] | [-0.25635, -0.10579] | 0.08850 |
| Test accuracy (pp) | -0.23346 | [-0.42400, -0.04292] | [-0.30212, -0.11597] | 0.11975 |
| Test accuracy (relative %) | -0.41882 | [-0.76059, -0.07705] | [-0.54187, -0.20813] | 0.21478 |

The joint rule requires the speed interval above one, both BPB intervals at or below zero and the test accuracy interval at or above zero. Validation accuracy is descriptive. These are individual intervals. With four independent signs even a unanimous change has two-sided sign-test p = 0.125. The intervals describe variation between seeds under a single training and test draw.

| Seed | First | Speed | Δ valid BPB | Δ test BPB | Δ test pp | Strict win |
|---|---|---:|---:|---:|---:|---|
| 452761 | wide | 1.875× | +0.03184 | +0.03313 | -0.305 | no |
| 774193 | middle | 1.870× | +0.01843 | +0.01924 | -0.055 | no |
| 336937 | middle | 1.836× | +0.03322 | +0.03424 | -0.275 | no |
| 931571 | wide | 1.861× | +0.03532 | +0.03686 | -0.299 | no |

Order sensitivity is descriptive with two pairs per order.

- Wide first gave 1.868× geometric speed and +0.03500 mean test BPB change.
- Middle first gave 1.853× geometric speed and +0.02674 mean test BPB change.

## Time to 2.740 validation BPB

Only full-size checkpoints qualify. Cells report the first qualifying step and cumulative seconds. A miss is right-censored at the end of the schedule. The score immediately before expansion still belongs to the compact model. No interpolation between eight-step checkpoints.

| Seed | Wide | Middle | Best wide BPB | Best middle BPB after growth |
|---|---:|---:|---:|---:|
| 452761 | 8 / 12.29 s | miss | 2.73787 | 2.76974 |
| 774193 | 16 / 21.42 s | miss | 2.73696 | 2.75678 |
| 336937 | 16 / 21.24 s | miss | 2.73792 | 2.77282 |
| 931571 | 8 / 12.28 s | miss | 2.73831 | 2.77425 |

Both arms crossed in 0 of 4 pairs. A complete paired time-to-target ratio is unavailable.

### Time to the best observed wide validation score

This retrospective comparison includes step zero. It gives the first measured full-size hit for each arm. The best observed reference checkpoint is selected after training.

| Seed | Best wide BPB | Wide step / time | Growth step / time |
|---|---:|---:|---:|
| 452761 | 2.73787 | 16 / 21.94 s | miss |
| 774193 | 2.73696 | 24 / 30.71 s | miss |
| 336937 | 2.73792 | 48 / 58.51 s | miss |
| 931571 | 2.73831 | 16 / 21.52 s | miss |

## Interpretation and accounting

- Wide averaged 1.87 s for setup, 0.15 s for transfer checks and 111.90 s for remaining training and evaluation. Effective throughput was 3,452 training targets/s including overhead.
- Middle averaged 2.01 s for setup, 0.12 s for transfer checks and 59.11 s for remaining training and evaluation. Effective throughput was 6,422 training targets/s including overhead.
- Estimated training matrix work uses 6 × 4,096 × (compact steps × 4,896,768 + wide steps × 113,849,856). It falls from 268.61 to 140.08 trillion FLOPs (47.8%). This proxy omits attention score products, AdamW, probes, initialization, growth and validation. It is not a hardware counter.
- The mean difference of 52.69 s equals 0.01464 T4 hours per schedule. Multiply by a local hourly rate for a conditional cost difference. This calculation assumes a fully occupied GPU and identical billing. There is no measured end-to-end monetary saving at convergence.
- All fits used Tesla T4, MLX 0.32.5, NumPy 2.5.5 and Python 3.13.18. Peak memory is the per-fit MLX allocation peak, averaged across seeds. Other CUDA allocations and reserved memory are outside that metric.
- The largest measured transfer discrepancy was 0.00012207 logits on two training rows. Both full-size schedules have matched random initialization hashes and training order, with matched prior hashes within each pair. The rate probe and optimizer restart differ between stages.
- Each timer includes construction, initial fingerprints, training, rate probes, expansion checks and 13 validation passes. Exclusions include common data preparation, warm-up, test evaluation, final hashing and checkpoint I/O. Top-level epochs and logged rates govern the runs. Per-size config defaults are templates.
- Three passes over 1,024 windows process 393,216 targets, including repeats. Validation covers 12,288 positions. The evaluation is byte prediction on code. Repeating seeds cannot establish performance on independent projects, convergence or the cost of large-corpus pretraining.

[Protocol](../../horizon_protocol.md) · [Raw runs](confirm/runs/) · [Environment and hashes](confirm/manifest.json) · [Reproduction](../../BENCHMARKS.md)
