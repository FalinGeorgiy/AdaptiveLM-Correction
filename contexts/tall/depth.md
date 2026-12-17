# When does a deeper network help?

Each count is the number of paired seeds on which the left arm has both higher next-token accuracy and lower BPB than the right at equal exposure. For example, 3 requires all three seeds. Columns correspond to the eight exported checkpoints. Count differences within each seed, never across unpaired runs.

First all is the first checkpoint at which all seeds lead. Through end gives the first checkpoint from which every remaining check leads on every seed. An advantage that starts on the last check has no follow-up. Neither column implies what happens beyond this budget.

| Left | Right | 12.6M | 25.2M | 37.7M | 50.3M | 62.9M | 75.5M | 88.1M | 100.7M | First all | Through end | Shared clock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 3/3 |
| 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 3/3 |
| 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 1/3 |
| 6 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 2/3 |
| 8 | 6 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/3 |
| 12 | 8 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/3 |
| 24 | 12 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/3 |
| 24 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/0 |
| 24 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/3 |
| 24 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/3 |
| 24 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/3 |
| 24 | 6 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/3 |
| 24 | 8 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 0/3 |
| grad | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 12.6M | 12.6M | 3/3 |
| grad | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | 0/3 |
| grad | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | 0/3 |
| grad | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | 0/3 |
| grad | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | 0/3 |
| grad | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | 0/3 |
| grad | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | 0/3 |
| grad | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | 3/3 |
| grad | prefix | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | 0/3 |

The shared-clock column uses the earlier final export within a pair as a deadline, then evaluates the latest verified checkpoint of each method available at that time. The denominator counts seeds with a measured checkpoint for both sides. A 0/0 means no overlap. The grid is coarse. These comparisons are exploratory and do not determine the registered accuracy allowance, time-to-target result or an optimal switching step.

[Primary comparisons](README.md) · [Measurements](long.csv)
