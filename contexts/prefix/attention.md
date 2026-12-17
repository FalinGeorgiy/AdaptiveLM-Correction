# Repeatability at 303M

Each condition starts a new process. Runs A through D use eager, graph, graph, eager with the same model seed, initial weight hash, 48 batches, LR schedule and fused AdamW. The first eight updates always run eagerly. Graph capture starts at update nine. This experiment is instrumented for correctness. Do not compare its durations.

| Mode | Pair | Same weights at 8 | Same weights at 48 | First unequal recorded loss |
|---|---|---|---|---:|
| default | A–D | False | False | 2 |
| default | B–C | False | False | 2 |
| default | A–B | False | False | 2 |
| default | D–C | False | False | 2 |
| math | A–D | True | True | none |
| math | B–C | True | True | none |
| math | A–B | True | True | none |
| math | D–C | True | True | none |
| deterministic | A–D | True | True | none |
| deterministic | B–C | True | True | none |
| deterministic | A–B | True | True | none |
| deterministic | D–C | True | True | none |

A–D and B–C measure repeatability within each backend. A–B and D–C change execution mode. A difference at update eight precedes capture. Loss agreement alone cannot guarantee identical state.

## Direct comparison with the first eager run of each mode

Cells count unequal tensors for weights / first moment / second moment. Each run also checks all AdamW update counters, the device learning rate and every static batch used after capture. RNG columns report whether CPU and CUDA generator states stayed unchanged over training.

| Mode | Arm | Step 1 | Step 8 | Step 9 | Step 48 | CPU RNG | GPU RNG |
|---|---|---|---|---|---|---|---|
| default | A | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |
| default | B | 101/105/105 | 245/245/245 | 245/245/245 | 245/245/245 | True | True |
| default | C | 98/105/105 | 245/245/245 | 245/245/245 | 245/245/245 | True | True |
| default | D | 99/105/105 | 245/245/245 | 245/245/245 | 245/245/245 | True | True |
| math | A | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |
| math | B | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |
| math | C | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |
| math | D | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |
| deterministic | A | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |
| deterministic | B | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |
| deterministic | C | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |
| deterministic | D | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | True | True |

## Isolated attention with fixed inputs

No model, optimizer or graph replay in this probe. Repeat one causal BF16 attention forward and vector-Jacobian product five times with identical tensors, QKV strides, upstream gradient and four heads. Count exact matches to the first result. Each head dimension is an isolated shape check, not a model training run.

| Mode | Head dimension | Autograd node | Forward matches | Gradient matches | Max absolute gradient difference |
|---|---:|---|---:|---:|---:|
| default | 24 | ScaledDotProductFlashAttentionBackward0 | 4/4 | 4/4 | 0 |
| default | 192 | ScaledDotProductFlashAttentionBackward0 | 4/4 | 4/4 | 0 |
| default | 256 | ScaledDotProductFlashAttentionBackward0 | 4/4 | 0/4 | 0.0004882812 |
| default | 512 | ScaledDotProductEfficientAttentionBackward0 | 4/4 | 0/4 | 0.001953125 |
| math | 24 | ToCopyBackward0 | 4/4 | 4/4 | 0 |
| math | 192 | ToCopyBackward0 | 4/4 | 4/4 | 0 |
| math | 256 | ToCopyBackward0 | 4/4 | 4/4 | 0 |
| math | 512 | ToCopyBackward0 | 4/4 | 4/4 | 0 |
| deterministic | 24 | ScaledDotProductFlashAttentionBackward0 | 4/4 | 4/4 | 0 |
| deterministic | 192 | ScaledDotProductFlashAttentionBackward0 | 4/4 | 4/4 | 0 |
| deterministic | 256 | ScaledDotProductFlashAttentionBackward0 | 4/4 | 4/4 | 0 |
| deterministic | 512 | ScaledDotProductEfficientAttentionBackward0 | 4/4 | 4/4 | 0 |

Math forces the math SDPA implementation only. Deterministic requests deterministic algorithms with the cuBLAS workspace setting and leaves attention dispatch enabled. These are separate conditions. No 1B model was rerun. One input and seed cannot establish general determinism or prove absence of all graph bugs.

Service cost USD 0.077792. [Code](../../attention_audit.py) · [Raw records](audit303.log) · [Job](audit303.json)
