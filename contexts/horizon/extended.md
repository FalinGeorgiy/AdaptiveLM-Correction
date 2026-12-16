# Eight-byte initialization with a scaled readout on E

**Joint interval criterion failed.** 0 of 4 seed pairs finished faster with no worse validation BPB, test BPB or test accuracy. The reference trains at 113,849,856 parameters throughout. The challenger takes 80 compact updates at 11,995,392 parameters, then 16 at full size.

![Mean validation loss against time and updates](extended.svg)

E uses D training and validation windows with a **new test** on four other files. Both wide and late have eight-byte initialization and the same output scale of 0.80. Compact runs last in every block. Use within-study comparisons only.

## Complete schedules

Arithmetic means over four seeds. Lower bits per byte (BPB) is better. The Pareto comparison uses seconds, validation BPB, test BPB and test accuracy on these means. It ignores model size and statistical uncertainty.

| Arm | Seconds | Valid BPB | Valid acc. | Test BPB | Test acc. | Peak GiB | Approx. TFLOP | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| wide | 113.30 | 2.59857 | 57.058% | 2.82388 | 56.802% | 7.24 | 268.61 | yes |
| late | 34.25 | 2.59907 | 56.956% | 2.82196 | 56.727% | 7.23 | 68.35 | yes |
| compact | 16.14 | 2.59895 | 56.934% | 2.82200 | 56.731% | 2.21 | 28.30 | yes |

### Did training itself improve validation loss?

Means across seeds at each step. The best common step minimizes mean validation BPB, including step zero. Changes are final minus initial. A positive change means training increased loss. Compact checkpoints are eligible in this diagnostic.

| Arm | Start BPB | Best step | Best mean BPB | Final BPB | Change | Final below start |
|---|---:|---:|---:|---:|---:|---:|
| wide | 2.59077 | 8 | 2.58773 | 2.59857 | +0.00781 | 0/4 |
| late | 2.59077 | 8 | 2.58822 | 2.59907 | +0.00830 | 0/4 |
| compact | 2.59077 | 8 | 2.58824 | 2.59895 | +0.00818 | 0/4 |

## Paired effects

Speed is wide seconds divided by late seconds. Time saved is wide minus late. Quality differences are late minus wide. Accuracy changes are percentage points (pp) or relative percent. Confidence limits use four paired differences, Student t with three degrees of freedom and all 256 ordered paired bootstrap resamples. Speed uses the log scale.

| Measure | Estimate | Paired 95% t interval | Bootstrap 95% | Sample SD |
|---|---:|---:|---:|---:|
| Speed (×, SD on log scale) | 3.30747 | [3.29670, 3.31827] | [3.30164, 3.31255] | 0.00205 |
| Seconds saved | 79.04180 | [78.58806, 79.49553] | [78.81835, 79.26575] | 0.28515 |
| Validation BPB | 0.00050 | [-0.00735, 0.00835] | [-0.00365, 0.00464] | 0.00493 |
| Test BPB | -0.00192 | [-0.01467, 0.01083] | [-0.00880, 0.00496] | 0.00801 |
| Validation accuracy (pp) | -0.10173 | [-0.22158, 0.01813] | [-0.16276, -0.04069] | 0.07532 |
| Test accuracy (pp) | -0.07553 | [-0.14448, -0.00659] | [-0.10986, -0.04120] | 0.04333 |
| Test accuracy (relative %) | -0.13291 | [-0.25398, -0.01183] | [-0.19323, -0.07259] | 0.07609 |

The joint rule requires the speed interval above one, both BPB intervals at or below zero and the test accuracy interval at or above zero. Validation accuracy is descriptive. These are individual intervals. With four independent signs even a unanimous change has two-sided sign-test p = 0.125. The intervals describe variation between seeds under a single training and test draw.

| Seed | First | Speed | Δ valid BPB | Δ test BPB | Δ test pp | Strict win |
|---|---|---:|---:|---:|---:|---|
| 960317 | wide | 3.298× | -0.00511 | -0.01000 | -0.131 | no |
| 405619 | late | 3.306× | -0.00219 | -0.00761 | -0.089 | no |
| 421139 | late | 3.311× | +0.00479 | +0.00467 | -0.040 | no |
| 821711 | wide | 3.314× | +0.00449 | +0.00526 | -0.043 | no |

Order sensitivity is descriptive with two pairs per order.

- Wide first gave 3.306× geometric speed and -0.00237 mean test BPB change.
- Late first gave 3.309× geometric speed and -0.00147 mean test BPB change.

## Time to 2.590 validation BPB

Only full-size checkpoints qualify. Cells report the first qualifying step and cumulative seconds. A miss is right-censored at the end of the schedule. The score immediately before expansion still belongs to the compact model. No interpolation between eight-step checkpoints.

| Seed | Wide | Late | Best wide BPB | Best late BPB after growth |
|---|---:|---:|---:|---:|
| 960317 | 8 / 12.60 s | miss | 2.58876 | 2.59948 |
| 405619 | 8 / 13.89 s | miss | 2.58763 | 2.59878 |
| 421139 | 8 / 12.72 s | miss | 2.58709 | 2.59840 |
| 821711 | 8 / 13.15 s | miss | 2.58701 | 2.59820 |

Both arms crossed in 0 of 4 pairs. A complete paired time-to-target ratio is unavailable.

### Time to the best observed wide validation score

This retrospective comparison includes step zero. It gives the first measured full-size hit for each arm. The best observed reference checkpoint is selected after training.

| Seed | Best wide BPB | Wide step / time | Growth step / time |
|---|---:|---:|---:|
| 960317 | 2.58876 | 8 / 12.60 s | miss |
| 405619 | 2.58763 | 24 / 32.36 s | miss |
| 421139 | 2.58709 | 8 / 12.72 s | miss |
| 821711 | 2.58701 | 8 / 13.15 s | miss |

## Interpretation and accounting

- Wide averaged 2.76 s for setup, 0.19 s for transfer checks and 110.35 s for remaining training and evaluation. Effective throughput was 3,471 training targets/s including overhead.
- Late averaged 2.56 s for setup, 0.16 s for transfer checks and 31.54 s for remaining training and evaluation. Effective throughput was 11,479 training targets/s including overhead.
- Compact averaged 1.03 s for setup, 0.00 s for transfer checks and 15.11 s for remaining training and evaluation. Effective throughput was 24,362 training targets/s including overhead.
- Estimated training matrix work uses 6 × 4,096 × (compact steps × 11,995,392 + wide steps × 113,849,856). It falls from 268.61 to 68.35 trillion FLOPs (74.6%). This proxy omits attention score products, AdamW, probes, initialization, growth and validation. It is not a hardware counter.
- The mean difference of 79.04 s equals 0.02196 T4 hours per schedule. Multiply by a local hourly rate for a conditional cost difference. This calculation assumes a fully occupied GPU and identical billing. There is no measured end-to-end monetary saving at convergence.
- All fits used Tesla T4, MLX 0.32.5, NumPy 2.5.5 and Python 3.13.18. Peak memory is the per-fit MLX allocation peak, averaged across seeds. Other CUDA allocations and reserved memory are outside that metric.
- The largest measured transfer discrepancy was 0.000242233 logits on two training rows. Both full-size schedules have matched random initialization hashes and training order, with matched prior hashes within each pair. The rate probe and optimizer restart differ between stages.
- Each timer includes construction, initial fingerprints, training, rate probes, expansion checks and 13 validation passes. Exclusions include common data preparation, warm-up, test evaluation, final hashing and checkpoint I/O. Top-level epochs and logged rates govern the runs. Per-size config defaults are templates.
- Three passes over 1,024 windows process 393,216 targets, including repeats. Validation covers 12,288 positions. The evaluation is byte prediction on code. Repeating seeds cannot establish performance on independent projects, convergence or the cost of large-corpus pretraining.

[Protocol](../../extended_protocol.md) · [Raw runs](extended/runs/) · [Environment and hashes](extended/manifest.json) · [Reproduction](../../BENCHMARKS.md)
