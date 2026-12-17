# Small capacity screen on NVIDIA RTX A6000

Development only, seed 196907, four first. PyTorch 2.6.0+cu124, CUDA 12.4, NumPy 2.2.2. Shared setup took 20.99 s.

| Active blocks | Final BPB | Accuracy | Final verified s | Peak MiB | Joint target step | Verified target s |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 1.733234 | 67.441% | 98.413 | 551.3 | miss | — |
| 12 | 1.609052 | 69.388% | 242.589 | 777.8 | 5376 | 210.117 |

The joint target requires BPB ≤ 1.65 and accuracy ≥ 69% at the same check, including verified reload.

- Matched updates. Full led at 22/24 checks. First step of a sustained final lead = 768.
- Matched time. Full led at 0/9 checks. No sustained final lead.

The time comparison uses the latest observed four-block score at each full-depth check within the common time window. A sustained final lead requires at least three consecutive qualifying checks through the end of the relevant sequence.

![Development curves](curves.svg)

[Conditional timing calculation](budget.md) · [Job record](job.json)

This comparison has no growth arm, no conventional full-depth tuning and no sealed test scores. It cannot certify a twofold speedup or generalization. [Design](../../small_protocol.md) · [Raw measurements](run.log)
