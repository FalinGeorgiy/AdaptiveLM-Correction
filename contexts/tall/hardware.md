# Hardware screen and charged amounts

The hardware screen used synthetic inputs at the exact training shape, BF16 and deterministic CUDA Graphs. For each tested depth it warmed up for 16 steps, then measured three groups of 32 updates. The table shows median milliseconds per update. No quality scores were collected on synthetic inputs.

| GPU | Quoted USD/h | 2 layers ms | 6 layers ms | 24 layers ms | Estimated update seconds per seed | Estimated update USD per seed | Probe USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| [rtx_a6000](speed-a.log) | 0.715 | 8.335 | 17.839 | 60.979 | 2409.8 | 0.4786 | 0.003440 |
| [rtx_6000_ada](speed-ada.log) | 1.001 | 4.446 | 9.010 | 29.258 | 1202.5 | 0.3344 | 0.023349 |
| [l40s](speed-ls.log) | 1.313 | 4.824 | 9.278 | 29.575 | 1243.6 | 0.4536 | 0.028456 |
| [l40](speed-l.log) | 1.196 | 4.756 | 9.484 | 31.156 | 1277.8 | 0.4245 | 0.021938 |
| [a100_80gb](speed-amp.log) | 1.885 | 4.484 | 9.463 | 31.858 | 1272.9 | 0.6665 | 0.034555 |

The projection interpolates the 2–6 and 6–24 layer times linearly and extrapolates one layer from 2–6. It weights each arm by its actual training schedule. It excludes data assembly, graph recording, ranking, checks and exports. The quoted rate was read before each submission. The most useful projection is the cost of each workload, since the lowest hourly price can still cost more per pass.

The training runs used rtx_6000_ada. The three paired training allocations cost USD 1.271213. Hardware probes cost USD 0.111738. **Total USD 1.382951** before any promotions. All fees here use the provider's recorded allocation charges.

[Measured training results](README.md) · [Quotes](quotes.json) · [Probe implementation](../../tall_speed.py)
