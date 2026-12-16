# Saving and reloading the 113.85M model

A single validation-only check with seed 519257. Both jobs use the same eight-byte prior and three epochs. The late job runs first. No model selection, independent test or confidence interval.

| Schedule | Fit (s) | Through save (s) | Reload and score (s) | Total (s) | Checkpoint bytes | Reloaded BPB | Validation accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| extended-late | 35.52 | 39.07 | 4.92 | 43.99 | 455,419,647 | 2.59885 | 56.974% |
| extended-wide | 113.54 | 126.72 | 4.70 | 131.42 | 455,419,647 | 2.61048 | 57.088% |

The full-width command took 2.99× as long through reload. Times include process startup, final weight fingerprints, local disk I/O and rescoring validation after the loader verified the saved weights. They exclude preparing shared data and installing the environment. The local CLI adds a shared initial permutation. This check is separate from the [four paired trials](extended.md).

[Measured script](../../checkpoint_check.py) · [Raw logs](checkpoint/runs/) · [Reproduction](../../BENCHMARKS.md)
