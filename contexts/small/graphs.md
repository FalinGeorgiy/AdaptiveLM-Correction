# CUDA graph replay and eager execution

All twelve blocks train from the first update. Graph ran first. Both backends use a device learning rate. Ratios divide eager time by the other time.

| Schedule | Final BPB | Accuracy | Peak MiB | Pass (s) | Target step | Verified target (s) | Time ratio to reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eager | 1.622519 | 68.835% | 794.1 | 263.143 | miss | — | reference |
| Replay | 1.622519 | 68.835% | 794.1 | 56.740 | miss | — | — |

| Compared with | Initial hash | Train segments | BPB checks | Accuracy checks | Target hash and step | Final hash |
|---|---|---:|---:|---:|---|---|
| Eager | equal | 24/24 | 24/24 | 24/24 | n/a | equal |
| Earlier scalar-rate full | equal | 0/24 | 0/24 | 0/24 | n/a | different |

Pass ratio = 263.143 / 56.740 = 4.638×. The pass includes capture where applicable and checkpoint verification.

At 50,331,648 training targets the verified pass processed 191,271 and 887,060 training targets/s for eager and replay respectively. Pass time saving = 78.44%.

The target comparison is censored. Do not interpret the pass ratio as time to the predeclared BPB and accuracy target.

![Full-depth execution by backend](graphs.svg)

The earlier scalar-rate control is an external consistency check. Only the two device-rate arms ran in the same allocation. This compares execution overhead and cannot establish a benefit from growth. No independent replication or cross-device inference.

[Protocol](../../small_graph.md) · [Raw log](graphs.log) · [Job](graphs.json)

API-attributed job cost USD 0.067097 before promotions.
