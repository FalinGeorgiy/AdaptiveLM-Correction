# Fresh full-depth execution pairs

1,399,104 parameters, 6,144 updates and 50,331,648 byte predictions per pass. Compare eager CUDA with graph replay on the same RTX A6000 allocation within each pair. A new initialization and permutation of complete batches are shared by both arms of each seed. The earlier pilot is excluded.

| Seed | First | Eager pass s | Graph pass s | Ratio | Eager target s | Graph target s | Final weights |
|---:|---|---:|---:|---:|---:|---:|---|
| [782903](repeat-782903.log) | eager | 238.191 | 57.572 | 4.137× | miss | miss | equal |
| [468701](repeat-468701.log) | graph | 130.251 | 56.196 | 2.318× | 124.368 | 53.750 | equal |
| [953021](repeat-953021.log) | eager | 130.860 | 56.426 | 2.319× | 118.968 | 51.644 | equal |

Geometric mean pass ratio 2.812×. Descriptive 95% Student interval on paired log ratios [1.225, 6.453]×. The unit is a paired seed, n = 3. With three seeds the interval is unstable and the order split is unbalanced. No token-level significance test.

![Verified pass times by seed](pairs.svg)

| Seed | Final BPB eager / graph | Final accuracy eager / graph | Train matches | BPB matches | Accuracy matches | Target step and hash | Peak MiB eager / graph |
|---:|---|---|---:|---:|---:|---|---:|
| 782903 | 1.632536 / 1.632536 | 68.646% / 68.646% | 24/24 | 24/24 | 24/24 | n/a | 794.1 / 794.1 |
| 468701 | 1.603876 / 1.603876 | 69.180% / 69.180% | 24/24 | 24/24 | 24/24 | equal | 794.1 / 794.1 |
| 953021 | 1.626492 / 1.626492 | 69.284% / 69.284% | 24/24 | 24/24 | 24/24 | equal | 794.1 / 794.1 |

Joint target of ≤ 1.65 BPB and ≥ 69% accuracy achieved by both arms in 2 pairs. Paired target ratios by seed are 468701 (2.314×), 953021 (2.304×). Misses have no time ratio. No replacement of missing times or pooling of only the successes into an overall target estimate.

Service cost USD 0.182076 before promotions. In-arm times include capture, training, checks, checkpoint writing, loading and rescoring. Shared startup, data preparation and discarded warm-up are excluded.

The comparison isolates execution, with full depth throughout. It says nothing about the merit of changing depth. Data are development only. No ordinary full-depth tuning or independent endpoint tests here.

[Protocol](../../replay_protocol.md) · [Paired runner](../../replay_pair.py)
