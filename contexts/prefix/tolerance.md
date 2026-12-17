# Exploratory two-percentage-point accuracy allowance

This analysis was requested after [the protocol](../../prefix_protocol.md) was frozen and after partial results were visible. It does not change the [primary outcome](README.md). Two percentage points refers to absolute next-byte accuracy on signal. This is separate from an allowable change in BPB. No new training or test-set access.

## Verified end of pass with an accuracy allowance

Within each paired seed, subtract two percentage points from the highest final accuracy of the five fixed prefixes. Use this same floor for growth and all fixed depths. There is no BPB filter here. Compare time through final save, reload and rescoring, including any earlier checkpoint overhead. A single fixed choice must satisfy the floor on every observed seed. Rank those choices by median verified pass time. This selection uses these seeds and needs independent replication.

| Arm | Meets floor | Worst loss (pp) | Median s | Median BPB | Median accuracy | Median paired ratio vs 12 |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 0/4 | 2.484 | 22.480 | 1.749182 | 66.675% | 2.516× |
| 6 | 4/4 | 1.413 | 30.692 | 1.700065 | 67.688% | 1.865× |
| 8 | 4/4 | 0.775 | 39.836 | 1.662622 | 68.315% | 1.434× |
| 10 | 4/4 | 0.696 | 47.547 | 1.647246 | 68.681% | 1.195× |
| 12 | 4/4 | 0.079 | 56.881 | 1.626702 | 68.968% | 1.000× |
| 8to12 | 4/4 | 0.739 | 51.547 | 1.657947 | 68.411% | 1.107× |

Fastest qualifying single fixed prefix across these seeds is 6 blocks.

| Seed | Best accuracy arm | Floor | Fastest eligible fixed | Fixed s | Fixed BPB | Growth s | Growth BPB | Growth loss (pp) | Fixed / growth if eligible |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 118043 | 12 | 67.153% | 6 | 31.142 | 1.688260 | 52.129 | 1.657968 | 0.677 | 0.597× |
| 296117 | 12 | 67.061% | 6 | 30.039 | 1.704558 | 50.965 | 1.657926 | 0.546 | 0.589× |
| 637871 | 10 | 66.829% | 6 | 31.095 | 1.712015 | 52.451 | 1.653916 | 0.482 | 0.593× |
| 859769 | 12 | 66.875% | 6 | 30.290 | 1.695573 | 50.449 | 1.662065 | 0.739 | 0.600× |

The per-seed choice is retrospective and can vary by seed. The denominator for the last column is growth time. Values below one favor the fixed alternative. The ratios versus twelve in the first table can include arms that missed the floor.

## Keep BPB ≤ 1.65 and reduce the accuracy threshold to 67%

Time at the first qualifying observation includes any strict checkpoint already taken then. There was no mandatory export at the new threshold. The last two columns consider only actual strict-target and final checkpoints. They give the earliest known qualifying verified times in this archive, not hypothetical first-hit export times. A dash denotes no observed qualifying point or checkpoint. Growth must reach full depth first.

| Seed | First fixed check (blocks) | Check s | Growth check s | First verified fixed (blocks) | Verified s | Growth verified s |
|---:|---:|---:|---:|---:|---:|---:|
| 118043 | 12 | 45.732 | — | 12 | 55.427 | — |
| 296117 | 10 | 41.289 | — | 10 | 47.265 | — |
| 637871 | 12 | 45.174 | — | 10 | 48.326 | — |
| 859769 | 10 | 45.009 | — | 10 | 47.066 | — |

| Arm | Seeds with joint observation | Seeds with qualifying verified checkpoint |
|---|---:|---:|
| 4 | 0/4 | 0/4 |
| 6 | 0/4 | 0/4 |
| 8 | 0/4 | 0/4 |
| 10 | 3/4 | 3/4 |
| 12 | 4/4 | 4/4 |
| 8to12 | 0/4 | 0/4 |

These rules answer different questions. Neither establishes statistical equivalence within two points on a new corpus. [Source](../../prefix_tolerance.py)
