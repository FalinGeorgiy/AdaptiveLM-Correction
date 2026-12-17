# Growth through the end of one pass

One development seed. Identical starts and stream hashes. Verified target time requires both BPB ≤ 1.65 and accuracy ≥ 69% at the same check. Growth must reach full depth. Timers include transfer checks, file writing, reload and rescoring.

| Schedule | Final BPB | Accuracy | Pass (s) | Estimated training TFLOP | Target (s) | Speed vs full | Speed vs fastest fixed hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four | 1.733234 | 67.441% | 98.413 | 170.699 | miss | — | — |
| Full | 1.609052 | 69.388% | 242.589 | 497.254 | 210.117 | — | — |
| staged | 1.722847 | 67.703% | 154.255 | 320.370 | miss | — | — |
| late | 1.733346 | 67.435% | 109.277 | 211.519 | miss | — | — |

The staged run used 4 → 6 → 8 → 12 blocks. Late used 4 → 12. Estimates count forward and backward matrix products in training, without evaluation or optimizer operations. A faster pass with a missed target does not count as a speedup.

## Changes versus full depth at 6,144 updates

- Staged missed endpoint parity. BPB change +0.113795, accuracy change -1.685 percentage points.
- Late missed endpoint parity. BPB change +0.124294, accuracy change -1.953 percentage points.

## Shared-prefix timing check

| Schedule | Time at step 2,048 (s) | BPB | Accuracy |
|---|---:|---:|---:|
| Four | 32.253 | 2.003423 | 62.372% |
| staged | 29.976 | 2.003423 | 62.372% |
| late | 29.539 | 2.003423 | 62.372% |

The same four-block prefix was trained in different positions and allocations. Hardware load and kernel behavior can affect time. No correction for timing drift is applied. These measurements do not establish noninferiority or population speedup. The held-out test is still sealed.

## How much of the global learning-rate schedule remains?

| Schedule | Newly enabled blocks | Step of first update | Updates remaining | Share of summed base rates |
|---|---|---:|---:|---:|
| staged | 5–6 | 2,049 | 4,096 | 45.25% |
| staged | 7–8 | 3,073 | 3,072 | 24.55% |
| staged | 9–12 | 4,097 | 2,048 | 10.99% |
| late | 5–12 | 5,377 | 768 | 2.55% |

Sum the scalar learning rates over the remaining updates and divide by their sum over the full pass. The upper blocks begin with fresh AdamW moments late in cosine decay. This is a schedule diagnostic. It does not measure parameter movement or establish causality. A controlled comparison would vary only the newly activated blocks’ local schedule while keeping the original baseline and target.

![Growth and fixed controls](growth.svg)

## Service usage

The four small-model jobs occupied 1238.12 billed seconds in total (0.3439 GPU-hours). The API attributed USD 0.236937 before any wallet promotions. This includes startup, data preparation, fixed controls, discarded probes and growth runs. It excludes time in the queue. Individual run timers are narrower.

[Protocol](../../small_horizon.md) · [Growth log](growth.log) · [All fixed depths](depths.md) · [Probe outcomes](forks.md)

Job records for [4 and 12](job.json), [8 and 6](middle.json), [forks](forks.json) and [growth](growth.json).
