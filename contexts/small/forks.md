# Depth probes from the same training state

| Origin step | Blocks | Stay / grow updates | BPB stay | BPB grow | Grow − stay accuracy (pp) | Decision |
|---:|---|---:|---:|---:|---:|---|
| 2,048 | 4 → 6 | 64 / 43 | 1.988766 | 1.998579 | -0.201 | stay |
| 2,048 | 4 → 6 | 512 / 346 | 1.948951 | 1.961998 | -0.174 | stay |
| 3,072 | 6 → 8 | 64 / 48 | 1.865030 | 1.867074 | +0.055 | stay |
| 3,072 | 6 → 8 | 512 / 386 | 1.841811 | 1.851494 | -0.323 | stay |
| 4,096 | 8 → 12 | 64 / 42 | 1.783927 | 1.802524 | -0.110 | stay |
| 4,096 | 8 → 12 | 512 / 343 | 1.764777 | 1.771889 | +0.253 | stay |

The short and long choices agreed at 3 of 3 related origins. Probe time was 62.061 s including all 2,611 discarded updates and restoration. The prescribed path and diagnostics took 140.024 s together after data preparation.

The short path is a prefix of each longer probe. Update budgets differ because the deeper step costs more. A decision to stay means the larger branch did not satisfy all three requirements for BPB, accuracy and gain per estimated training FLOP.

No independent seeds, no held-out test and no measured online speedup. Agreement alone is uninformative if all decisions are identical. These observations cannot rule out a later payoff.

[Protocol](../../small_forks.md) · [Raw log](forks.log) · [Job](forks.json)
