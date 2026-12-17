# Partial physical-depth screen on Apple M1

**One of four planned pairs finished.** The run stopped to free local resources during the eight-block fit of the second pair. Final test scoring was gated on all eight completed fits, so there are no test scores, confidence intervals or confirmed crossover. The [full-study report](../../capacity_report.py) deliberately rejects this incomplete set.

Both depths selected recipe 2 from [four trials each](grid.json) on the tuning files. The peak learning rate was 0.003 with 128 warm-up steps and half-scale initial residual output projections. Seed 86417 trained four blocks first, then eight. These are physically different, conventionally initialized networks with the same input order. Each saw 12,582,912 next-byte targets from CPython and Apache Arrow.

| Blocks | Parameters | Final watch BPB | Watch accuracy | Through reload | First watch BPB ≤ 2.00 | Last watch BPB within 120 s |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 240,000 | 1.666458 | 69.165% | 194.98 s | 4,608 steps / 81.46 s | 1.84581 at 6,656 |
| 8 | 438,912 | 1.575530 | 70.354% | 368.24 s | 3,584 steps / 96.71 s | 1.94971 at 4,096 |

At equal updates, eight blocks first led by at least 0.005 watch BPB with no lower accuracy at step 2,560 and maintained this lead through 12,288. This describes one pair only. Four blocks reached the fixed target sooner and had lower loss under the 120-second limit. This screen measured neither automatic depth changes nor scaling on a T4.

[Protocol](../../capacity_protocol.md) · [Environment](manifest.json) · [Complete pair](runs/) · [Second seed excerpt](partial.txt)

The partial console rows contain seed, depth, recipe index, step, rounded watch BPB and cumulative fit seconds. Step 8,192 was the last printed update. No incomplete weights or input source archives are included here.
