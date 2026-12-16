# Four-byte full width vs eight-byte growth on F

**Joint interval criterion passed.** 4 of 4 seed pairs finished faster with no worse validation BPB, test BPB or test accuracy. The reference trains at 113,849,856 parameters throughout. The challenger takes 80 compact updates at 11,995,392 parameters, then 16 at full size.

![Mean validation loss against time and updates](recipes.svg)

F compares the entire recipe on four more test files. Both arms use a 0.80 readout multiplier. The four-byte wide and eight-byte late models start from different predictors. This contrast mixes initialization, compact learning rate, optimizer restart and expansion. See [the matched study](extended.md) to isolate the training schedule.

## Complete schedules

Arithmetic means over four seeds. Lower bits per byte (BPB) is better. The Pareto comparison uses seconds, validation BPB, test BPB and test accuracy on these means. It ignores model size and statistical uncertainty.

| Arm | Seconds | Valid BPB | Valid acc. | Test BPB | Test acc. | Peak GiB | Approx. TFLOP | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| wide | 114.03 | 2.66162 | 55.548% | 2.99389 | 51.509% | 7.24 | 268.61 | no |
| late | 34.37 | 2.59849 | 56.964% | 2.97580 | 52.477% | 7.23 | 68.35 | yes |

### Did training itself improve validation loss?

Means across seeds at each step. The best common step minimizes mean validation BPB, including step zero. Changes are final minus initial. A positive change means training increased loss. Compact checkpoints are eligible in this diagnostic.

| Arm | Start BPB | Best step | Best mean BPB | Final BPB | Change | Final below start |
|---|---:|---:|---:|---:|---:|---:|
| wide | 2.67216 | 96 | 2.66162 | 2.66162 | -0.01055 | 4/4 |
| late | 2.59077 | 8 | 2.58959 | 2.59849 | +0.00772 | 0/4 |

### Where does the final gap come from?

Pair seeds before averaging. For each metric the final gap equals the starting gap plus the difference between training changes. Gaps are late minus wide. The BPB and accuracy signs have opposite meanings.

| Validation metric | Gap at step 0 | Gap from subsequent changes (95% t) | Gap at step 96 |
|---|---:|---:|---:|
| BPB | -0.08140 | +0.01827 [+0.01666, +0.01987] | -0.06313 |
| Accuracy (pp) | +1.44043 | -0.02441 [-0.15647, +0.10764] | +1.41602 |

Step zero compares different initialized functions. Changes include both training and transfer. This is an accounting identity. It cannot identify the separate causal effects of the history length, the number of selected contexts or the optimizer. Test scores are available only at step 96.

## Paired effects

Speed is wide seconds divided by late seconds. Time saved is wide minus late. Quality differences are late minus wide. Accuracy changes are percentage points (pp) or relative percent. Confidence limits use four paired differences, Student t with three degrees of freedom and all 256 ordered paired bootstrap resamples. Speed uses the log scale.

| Measure | Estimate | Paired 95% t interval | Bootstrap 95% | Sample SD |
|---|---:|---:|---:|---:|
| Speed (×, SD on log scale) | 3.31828 | [3.28091, 3.35607] | [3.29836, 3.33831] | 0.00712 |
| Seconds saved | 79.66511 | [79.11953, 80.21069] | [79.44402, 80.00080] | 0.34287 |
| Validation BPB | -0.06313 | [-0.06474, -0.06152] | [-0.06414, -0.06238] | 0.00101 |
| Test BPB | -0.01810 | [-0.01962, -0.01658] | [-0.01900, -0.01731] | 0.00096 |
| Validation accuracy (pp) | 1.41602 | [1.28396, 1.54807] | [1.35498, 1.49333] | 0.08299 |
| Test accuracy (pp) | 0.96741 | [0.92639, 1.00842] | [0.94757, 0.98877] | 0.02577 |
| Test accuracy (relative %) | 1.87815 | [1.79672, 1.95958] | [1.83875, 1.92053] | 0.05117 |

The joint rule requires the speed interval above one, both BPB intervals at or below zero and the test accuracy interval at or above zero. Validation accuracy is descriptive. These are individual intervals. With four independent signs even a unanimous change has two-sided sign-test p = 0.125. The intervals describe variation between seeds under a single training and test draw.

| Seed | First | Speed | Δ valid BPB | Δ test BPB | Δ test pp | Strict win |
|---|---|---:|---:|---:|---:|---|
| 708331 | late | 3.295× | -0.06222 | -0.01705 | +0.943 | yes |
| 395459 | wide | 3.302× | -0.06286 | -0.01789 | +0.974 | yes |
| 151433 | wide | 3.344× | -0.06287 | -0.01809 | +0.952 | yes |
| 875339 | late | 3.333× | -0.06457 | -0.01937 | +1.001 | yes |

Order sensitivity is descriptive with two pairs per order.

- Wide first gave 3.323× geometric speed and -0.01799 mean test BPB change.
- Late first gave 3.314× geometric speed and -0.01821 mean test BPB change.

## Time to 2.640 validation BPB

Only full-size checkpoints qualify. Cells report the first qualifying step and cumulative seconds. A miss is right-censored at the end of the schedule. The score immediately before expansion still belongs to the compact model. No interpolation between eight-step checkpoints.

| Seed | Wide | Late | Best wide BPB | Best late BPB after growth |
|---|---:|---:|---:|---:|
| 708331 | miss | 88 / 24.86 s | 2.66096 | 2.59820 |
| 395459 | miss | 88 / 25.22 s | 2.66077 | 2.59904 |
| 151433 | miss | 88 / 24.82 s | 2.66060 | 2.59773 |
| 875339 | miss | 88 / 24.85 s | 2.66214 | 2.59768 |

Both arms crossed in 0 of 4 pairs. A complete paired time-to-target ratio is unavailable.

### Time to the best observed wide validation score

This retrospective comparison includes step zero. It gives the first measured full-size hit for each arm. The best observed reference checkpoint is selected after training.

| Seed | Best wide BPB | Wide step / time | Growth step / time |
|---|---:|---:|---:|
| 708331 | 2.66096 | 88 / 104.86 s | 88 / 24.86 s |
| 395459 | 2.66077 | 56 / 68.30 s | 88 / 25.22 s |
| 151433 | 2.66060 | 96 / 114.37 s | 88 / 24.82 s |
| 875339 | 2.66214 | 72 / 85.73 s | 88 / 24.85 s |

## Interpretation and accounting

- Wide averaged 2.10 s for setup, 0.16 s for transfer checks and 111.77 s for remaining training and evaluation. Effective throughput was 3,448 training targets/s including overhead.
- Late averaged 2.64 s for setup, 0.15 s for transfer checks and 31.57 s for remaining training and evaluation. Effective throughput was 11,442 training targets/s including overhead.
- Estimated training matrix work uses 6 × 4,096 × (compact steps × 11,995,392 + wide steps × 113,849,856). It falls from 268.61 to 68.35 trillion FLOPs (74.6%). This proxy omits attention score products, AdamW, probes, initialization, growth and validation. It is not a hardware counter.
- The mean difference of 79.67 s equals 0.02213 T4 hours per schedule. Multiply by a local hourly rate for a conditional cost difference. This calculation assumes a fully occupied GPU and identical billing. There is no measured end-to-end monetary saving at convergence.
- All fits used Tesla T4, MLX 0.32.5, NumPy 2.5.5 and Python 3.13.18. Peak memory is the per-fit MLX allocation peak, averaged across seeds. Other CUDA allocations and reserved memory are outside that metric.
- The largest measured transfer discrepancy was 0.000228882 logits on two training rows. Both full-size schedules have matched random initialization hashes and training order, with different prior hashes within each pair. The rate probe and optimizer restart differ between stages.
- Each timer includes construction, initial fingerprints, training, rate probes, expansion checks and 13 validation passes. Exclusions include common data preparation, warm-up, test evaluation, final hashing and checkpoint I/O. Top-level epochs and logged rates govern the runs. Per-size config defaults are templates.
- Three passes over 1,024 windows process 393,216 targets, including repeats. Validation covers 12,288 positions. The evaluation is byte prediction on code. Repeating seeds cannot establish performance on independent projects, convergence or the cost of large-corpus pretraining.

[Protocol](../../recipes_protocol.md) · [Raw runs](recipes/runs/) · [Environment and hashes](recipes/manifest.json) · [Reproduction](../../BENCHMARKS.md)
