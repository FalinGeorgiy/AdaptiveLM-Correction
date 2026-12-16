# Does balancing byte frequencies help smaller batches?

Six paired seeds, two known C/C++ splits and 18 runs. All methods use 32 windows for three epochs. Uniform and balanced sampling then train on 24 of 32 windows per step. All methods update every layer. See the [study plan](../selection.md) and [run metadata](manifest.json).

![Time and training targets by split and seed relative to full training](cost.svg)

## Time to the same validation quality

A target is the best full validation score for that seed plus 0.03 bits per byte (BPB). Each cell gives seconds, epoch and total training targets processed at the first qualifying epoch. A dash means the run did not reach the threshold.

| Split | Seed | Target BPB | Full | Uniform | Balanced |
|---|---:|---:|---:|---:|---:|
| A | 631 | 3.7307 | 17.97 s · 9 · 294,912 | 18.12 s · 10 · 270,336 | 18.48 s · 10 · 270,336 |
| A | 632 | 3.7674 | 12.59 s · 10 · 327,680 | 21.57 s · 11 · 294,912 | 23.52 s · 12 · 319,488 |
| A | 633 | 3.7175 | 9.35 s · 8 · 262,144 | 9.99 s · 10 · 270,336 | 9.98 s · 10 · 270,336 |
| B | 641 | 4.1937 | 17.41 s · 8 · 262,144 | 15.38 s · 8 · 221,184 | 15.11 s · 8 · 221,184 |
| B | 642 | 4.1781 | 9.36 s · 8 · 262,144 | 7.33 s · 7 · 196,608 | 8.60 s · 8 · 221,184 |
| B | 643 | 4.1988 | 10.44 s · 9 · 294,912 | 9.15 s · 9 · 245,760 | 7.96 s · 8 · 221,184 |

## End-to-end results

Times are medians over three runs per split. Total time includes validation and row selection. Selection is the elapsed time spent choosing and gathering rows on the CPU within each run. Test scores are means from the final weights. The last column gives the change relative to full training, where a positive value indicates higher loss.

| Split | Method | Hits | Time to target (s) | Total (s) | Selection (ms) | Test BPB | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Full | 3/3 | 12.59 | 15.22 | 0.0 | 3.8539 | +0.0000 |
| A | Uniform | 3/3 | 18.12 | 21.53 | 30.8 | 3.8615 | +0.0076 |
| A | Balanced | 3/3 | 18.48 | 21.90 | 145.0 | 3.8603 | +0.0063 |
| B | Full | 3/3 | 10.44 | 14.10 | 0.0 | 3.9293 | +0.0000 |
| B | Uniform | 3/3 | 9.15 | 12.14 | 26.8 | 3.9293 | +0.0001 |
| B | Balanced | 3/3 | 8.60 | 12.54 | 142.5 | 3.9326 | +0.0034 |

Each full run processes 393,216 targets. Each smaller-batch run processes 319,488, a reduction of 18.75% across 96 updates. The number of targets needed to reach the threshold can differ from these totals.

A practical speedup requires hitting every target, reducing median time to target on each split, and increasing average test loss by at most 0.03 BPB per split. A split with any miss has no median time to target.

- **Uniform** reached 6 of 6 targets and beat full training on time to target in 3 of 6 pairs. It missed the speedup criterion.
- **Balanced** reached 6 of 6 targets and beat full training on time to target in 3 of 6 pairs. It missed the speedup criterion.

Both smaller-batch methods reached their targets in 6 pairs. Balanced sampling reached the target first in 3 of those pairs. Balanced sampling had lower final test BPB in 2 of 6 pairs.

## Gradient check outside the timing runs

We replayed the three warm-up epochs for each seed and compared both partitions on the first batch of epoch 4 with the same model state. For each partition we enumerated all four groups that could be omitted. RMS is the root mean square of the four relative L2 errors against the full raw gradient. The final column shows the larger of the two relative errors after averaging each partition's four gradients.

| Seed | Uniform RMS | Balanced RMS | Max error of the mean |
|---:|---:|---:|---:|
| 631 | 0.409171 | 0.371176 | 4.13e-07 |
| 632 | 0.290894 | 0.285590 | 3.55e-07 |
| 633 | 0.371768 | 0.371768 | 4.26e-07 |
| 641 | 0.274888 | 0.224817 | 3.15e-07 |
| 642 | 0.269258 | 0.226533 | 2.97e-07 |
| 643 | 0.287764 | 0.287798 | 3.46e-07 |

Balancing reduced RMS error on 4 of 6 diagnostic batches. The expectation check concerns raw gradients before clipping. It does not imply identical optimizer steps. The small sample and variable device speed limit conclusions about other workloads.

## Rebuild this report

From the repository root, run the following command using Python 3.10 or later. No GPU, training data or third-party packages are needed for analysis.

```sh
python3 sampling_report.py sampling > rebuilt.md
python3 sampling_report.py sampling --svg > cost.svg
```

Use `--json` for the individual measurements and comparisons. The [training logs](runs/) and [gradient checks](audit/) are separate.
