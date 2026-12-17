# Four fixed depths, one development seed

Shared initialization, 1,399,104 resident parameters. Jobs ran four then twelve, and eight then six. The models share one recipe. The second pair was added after the initial screen began.

| Blocks | Active parameters | Final BPB | Final accuracy | Verified pass (s) | First joint step | Verified target (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 507,456 | 1.733234 | 67.441% | 98.413 | miss | — |
| 6 | 730,368 | 1.696280 | 67.975% | 125.116 | miss | — |
| 8 | 953,280 | 1.671694 | 68.240% | 165.726 | miss | — |
| 12 | 1,399,104 | 1.609052 | 69.388% | 242.589 | 5,376 | 210.117 |

The fastest observed verified checkpoint satisfying both thresholds came from 12 blocks at 210.117 seconds.

![Four depth curves](depths.svg)

## End of common support

| Budget | Best BPB depth | BPB | Accuracy | Latest completed step |
|---|---:|---:|---:|---:|
| 6,144 updates | 12 | 1.609052 | 69.388% | 6,144 |
| 98.255 seconds | 4 | 1.733234 | 67.441% | 6,144 |
| 170.699 estimated training TFLOP | 4 | 1.733234 | 67.441% | 6,144 |

[Every common budget and all candidates](frontier.csv) · [First pair](README.md) · [Additional controls](middle.log) · [Protocol](../../small_middle.md)

Budgets use the union of observed checks inside the shared range. Take the last available measurement at each limit, then the lowest BPB, with higher accuracy and smaller depth breaking ties. This descriptive envelope cannot serve as a switching policy. Each score is from an independent trajectory.

FLOPs approximate training only as three times the forward matrix products including dense attention and output head. Timers include routine checks. Target times additionally include saving, loading and rescoring. Separate allocations confound timing, and tuning and independent test evaluation remain outstanding.
