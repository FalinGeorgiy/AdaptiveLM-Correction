# A matched 2,048-step depth experiment on a Tesla T4

**The primary interval rule passed (4/4 strict wins).** The additional cross-project rule passed (4/4 strict wins). The speed ratio over all updates was 1.970×. The same-project test changed by -0.10893 bits per byte (BPB) and +1.847 accuracy percentage points.

![Validation BPB by wall time and updates](comparison.svg)

Both arms start with the **same 113,849,856 weights** within a pair. The first four blocks have ordinary random residual projections. The final twelve blocks start as identities in both arms. Full updates every block from the start. Grow trains four blocks for 1,536 steps and all sixteen for the last 512. The learning rate, optimizer settings, batches and evaluation grid match. This compares the two schedules under a shared identity initialization. Conventional random initialization in all sixteen blocks remains a separate baseline.

## Endpoint means

| Schedule | Seconds | Validation BPB | Validation acc. | Test BPB | Test acc. | Transfer BPB | Transfer acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 198.70 | 1.92550 | 64.463% | 2.01344 | 62.696% | 3.28902 | 46.735% |
| grow | 100.82 | 1.82337 | 66.223% | 1.90451 | 64.544% | 3.22964 | 48.012% |
| Eight-byte table | — | 2.11570 | 62.698% | 2.13802 | 61.752% | 3.57100 | 45.003% |

The table is a descriptive reference fitted separately with [the earlier estimator](../../stream_reference.py) and a fixed 0.80 logit multiplier. This CPU reference has no paired time or seed interval. Neither neural model uses it. Its scores are never used for selection.

## Paired effects at step 2,048

Speed divides full time by growth time. Time saved subtracts growth time from full time. BPB and accuracy differences subtract full from growth. Negative BPB and positive accuracy changes favor growth. Accuracy is in percentage points.

| Paired measure | Estimate | 95% Student interval | 95% bootstrap | Sample SD |
|---|---:|---:|---:|---:|
| Speed (×) | 1.97035 | [1.89852, 2.04489] | [1.92520, 1.99557] | 0.02334 |
| Seconds saved | 97.87182 | [90.68258, 105.06106] | [93.37708, 100.37413] | 4.51806 |
| Validation BPB | -0.10212 | [-0.10917, -0.09508] | [-0.10594, -0.09831] | 0.00443 |
| Validation accuracy (pp) | 1.76010 | [1.49513, 2.02507] | [1.62811, 1.89209] | 0.16652 |
| Test BPB | -0.10893 | [-0.11514, -0.10272] | [-0.11264, -0.10579] | 0.00390 |
| Test accuracy (pp) | 1.84746 | [1.69235, 2.00256] | [1.76849, 1.92642] | 0.09747 |
| Transfer BPB | -0.05937 | [-0.07463, -0.04411] | [-0.06670, -0.05137] | 0.00959 |
| Transfer accuracy (pp) | 1.27735 | [1.05186, 1.50284] | [1.14822, 1.39866] | 0.14171 |

| Seed | First run | Full s | Grow s | Speed | Δ valid BPB | Δ test BPB | Δ test pp | Δ transfer BPB | Δ transfer pp | Strict win |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 170931 | full | 192.06 | 100.94 | 1.903× | -0.09806 | -0.10797 | +1.727 | -0.06566 | +1.302 | yes |
| 612499 | grow | 200.87 | 100.72 | 1.994× | -0.10550 | -0.11420 | +1.936 | -0.05748 | +1.269 | yes |
| 340219 | grow | 200.33 | 100.71 | 1.989× | -0.09855 | -0.10874 | +1.917 | -0.06774 | +1.097 | yes |
| 891317 | full | 201.52 | 100.92 | 1.997× | -0.10638 | -0.10481 | +1.810 | -0.04661 | +1.442 | yes |

The primary rule needs a lower speed bound above one, upper validation and test BPB bounds at or below zero and a lower test accuracy bound of zero or better. The cross-project rule additionally requires the same BPB and accuracy bounds on transfer. These are individual 95% Student intervals over four paired runs with three degrees of freedom. Bootstrap limits enumerate all 256 ordered resamples of four pairs. Speed uses log ratios, including for its SD. Even four signs in agreement have a two-sided sign-test p-value of 0.125. Seed variation on a single corpus and GPU cannot capture variability across corpora and sessions.

- Full first, two pairs. Geometric speed 1.949×, mean test BPB change -0.10639.
- Grow first, two pairs. Geometric speed 1.992×, mean test BPB change -0.11147.

## Time to 2.50 validation BPB

Every validation forward executes all 16 blocks. Dormant blocks remain exact identities until the switch. The target can therefore be reached before those blocks receive any gradient. The first observed hit has a 128-update resolution. An unobserved crossing is a miss. Test accuracy is measured only at the end.

| Seed | Full step / seconds | Grow step / seconds | Best full BPB (step) | Best grow BPB (step) |
|---|---:|---:|---:|---:|
| 170931 | 1024 / 93.88 | 896 / 32.41 | 1.93135 (2048) | 1.83329 (2048) |
| 612499 | 1024 / 102.86 | 896 / 32.27 | 1.92854 (2048) | 1.82304 (2048) |
| 340219 | 1024 / 102.15 | 768 / 27.88 | 1.91667 (2048) | 1.81812 (2048) |
| 891317 | 1024 / 103.34 | 896 / 32.27 | 1.92543 (2048) | 1.81905 (2048) |

Geometric speed to the validation target was 3.226× (95% t interval 2.766–3.762×).

### How long to match the reference endpoint?

This retrospective check takes each full run's final validation loss as a threshold. The two schedules are compared at their first recorded hits. A lower time to an easy target can coexist with a miss at a more demanding threshold.

| Seed | Reference BPB | Full step / seconds | Grow step / seconds |
|---|---:|---:|---:|
| 170931 | 1.93135 | 2048 / 192.06 | 1792 / 76.68 |
| 612499 | 1.92854 | 2048 / 200.87 | 1792 / 76.46 |
| 340219 | 1.91667 | 2048 / 200.33 | 1792 / 76.41 |
| 891317 | 1.92543 | 2048 / 201.52 | 1792 / 76.63 |

The geometric ratio for matching each reference endpoint was 2.595× (95% paired t interval 2.499–2.695×). This comparison uses development scores selected after the runs. It cannot provide a test-set time to quality.

## Resource accounting

| Mean per run | Setup s | Validation s | Other timed work s | Targets/s | Peak allocated GiB | Peak reserved GiB | Approx. TFLOP | Retries (total) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 3.32 | 20.16 | 175.21 | 10,555 | 2.06 | 2.27 | 1,432.6 | 0 |
| grow | 2.94 | 19.61 | 78.27 | 20,800 | 2.06 | 2.26 | 630.2 | 0 |

- One training pass uses 2,048 × 8 × 128 = 2,097,152 targets. A four-block forward uses 28,832,256 parameters, including embeddings and the head. All weights are resident from the start. The 6ND training estimate uses 6 × 1,024 × (short updates × 28,832,256 + full updates × 113,849,856). Estimated work fell by 56.0%. This proxy omits attention score products, retries, validation and optimizer work.
- The full-schedule time reduction was 49.3%, or 0.02719 GPU-hours per run. Multiply by an hourly rate for a conditional cost estimate. This measures a fixed update budget. There was no metered financial saving.
- Timers include construction, initial fingerprints, transferring train and validation rows to the device, optimizer setup, switch checks, updates, overflow retries and 17 full-depth validation passes. Warm-up, common data downloads and sampling, final weight hashing, test scoring and disk writes are excluded. Peak bytes use the PyTorch CUDA allocator.
- Tesla T4 in Google Colab, PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18 and NumPy 2.4.6. FP16 autocast with FP32 optimizer state. Power limits and external GPU load were unobserved.
- The 16,384 training windows came from 322 files in SQLite and Protocol Buffers. Validation has 65,536 positions in 44 other files. The same-project test has 131,072 positions in 48 more files. Transfer uses 131,072 positions from Zstandard and Dear ImGui. Deduplication excludes exact 129-byte matches. Similar code can remain. These metrics measure next-byte prediction. They cannot establish program correctness.

[Fixed design](../../stream_protocol.md) · [Run ledger](runs.csv) · [Raw JSON](runs/) · [Environment and hashes](manifest.json) · [Reproduction](../../BENCHMARKS.md)
