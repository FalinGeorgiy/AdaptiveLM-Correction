# How much should new blocks move?

**Transition check passed. Endpoint check failed.** The transition requires ramp BPB at step 3,200 to improve on immediate activation and stay at or below the common starting loss. The endpoint requires no worse validation BPB or accuracy than either alternative at 4,096.

One fresh seed (638129) on a Tesla T4 used the same curl and Abseil split. All three continuations start from a single 113.85M state at step 3,072 (1.770945 validation BPB, 66.927% accuracy). They share the same AdamW moments, step counters, loss scaler and remaining 1,024 batches. Fingerprints and starting validation scores matched.

Grow uses the usual learning rate from the first update with all 16 blocks. Four trains only the first four blocks throughout. Ramp trains all 16 with a 128-update linear warm-up to 1/√12 of the base rate for the 12 new blocks. This changes their weight decay step as well.

| Continuation | BPB at 3,200 | Change from 3,072 | Final BPB | Final accuracy | Tail seconds | Overflow retries |
|---|---:|---:|---:|---:|---:|---:|
| grow | 1.786688 | +0.015743 | 1.679113 | 68.399% | 98.92 | 0 |
| four | 1.755007 | -0.015938 | 1.667344 | 68.575% | 32.15 | 0 |
| ramp | 1.768618 | -0.002327 | 1.672680 | 68.483% | 97.12 | 0 |

![Validation BPB by step and elapsed seconds from a shared state](comparison.svg)

## Validation bits per byte by update

| Update | Grow | Four | Ramp | Ramp minus four |
|---:|---:|---:|---:|---:|
| 3,200 | 1.786688 | 1.755007 | 1.768618 | +0.013611 |
| 3,328 | 1.767684 | 1.738760 | 1.751515 | +0.012755 |
| 3,456 | 1.741118 | 1.722324 | 1.729757 | +0.007433 |
| 3,584 | 1.718867 | 1.701433 | 1.708767 | +0.007334 |
| 3,712 | 1.710226 | 1.693084 | 1.699902 | +0.006818 |
| 3,840 | 1.696863 | 1.680769 | 1.686670 | +0.005901 |
| 3,968 | 1.681575 | 1.670633 | 1.674304 | +0.003671 |
| 4,096 | 1.679113 | 1.667344 | 1.672680 | +0.005337 |

Lower BPB is better. These are eight repeated observations on one shared prefix. The fixed run order was grow, four, ramp. Tail time includes training and validation only, excluding the common prefix, cloning, state checks and saving. This is a validation-only development study. It provides no independent test scores, seed interval or end-to-end speed estimate.

[Protocol](../../fork_protocol.md) · [Raw records](runs/) · [Environment](manifest.json) · [Training and checks](../../BENCHMARKS.md)
