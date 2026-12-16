# Grow after seven updates

The primary comparison is **grow vs. wide**, both with the best manual peak rate used in the earlier wide pilot. We also evaluate a training-only automatic rate estimate with and without growth. The four recipes share a final architecture, optimizer, batch order and eight gradient evaluations. They use different amounts of compute.

| Mode | Compact steps | Wide steps | AdamW peak |
|---|---:|---:|---|
| wide | 0 | 8 | 0.000002 |
| wide-auto | 0 | 8 | Estimated once |
| grow | 7 | 1 | 0.000002 |
| grow-auto | 7 | 1 | Estimated once per size |

## What changes during growth?

Start with the three-byte prior on six blocks of width 128. After seven updates, replicate the trained residual stream six times. Copy the trained LayerNorm scales and offsets. Average replicated inputs at each projection and multiply queries and keys by the fourth root of six to offset the new attention temperature. Place the old value channels at the start of each head. Initialize unused channels and ten extra residual blocks with zero output. Start fresh AdamW moments at the switch and continue the original cosine schedule. All parameters are trainable. At the end, save an ordinary 16-block, width-768 checkpoint.

Compare all 256 logits across the first two training windows before and after the switch. Abort above 0.005 maximum absolute error or if any new block's feed-forward output matrix stays zero after the final step. Reopen each checkpoint and require equal test accuracy and test BPB within 0.00001.

## Automatic rate

On the first step of a stage, take one trial AdamW displacement at 0.00001. Measure mean forward KL divergence in nats on the first eight sequences of the next training batch, wrapping to the first batch for the last step. The training counts already include these examples. They are a sensitivity probe, not held-out data.

Estimate the peak as the trial rate times the square root of 0.00005 divided by the measured divergence, with a denominator floor of 1e-12 and rate bounds of 1e-8 and 0.0003. Rescale the displacement and apply the cosine multiplier for the current global step. Reuse the Adam moments. The local quadratic approximation targets a size of prediction change and gives no bound on future steps. The fixed rates remain the controls. The target was informed by first-step training probes on A and B. No validation or test labels feed the rate estimate.

## Evaluation

Use 256 training, 96 validation and 128 test windows, 128 targets each per split. A and B reuse Lua and fmt from development. C is a new project pair from [zlib](https://github.com/madler/zlib/tree/v1.3.1) and [GoogleTest](https://github.com/google/googletest/tree/v1.15.2). Training uses deflate.c and gtest.cc, validation uses trees.c and gtest-port.cc, and test uses inflate.c and gtest-printers.cc. [Archive hashes and sampling](generalization.py) are fixed before the first C model run. Each split trains its own model from scratch. C tests the recipe on different projects, not cross-project zero-shot transfer.

Use two seeds per split with [reversed orders](growth_design.py), a shared random wide starting hash and identical ordered training bytes. Warm each method on a subset of A. Charge all model construction, initial fingerprinting, count estimation, probing, gradient updates, switching, transfer checks and validation. Exclude shared data preparation, test evaluation, final hashing and checkpoint I/O. Report median time, mean test scores and per-seed ratios of wide time to candidate time.

A strict win requires lower total time, no higher validation or test bits per byte (BPB) and no lower test accuracy than wide in the same seed. Report all losses as well as wins. Include the direct statistical table and a separate compact model trained for eight steps with seed 790 as untimed quality controls. The design measures time to an early checkpoint. It does not assess training beyond one epoch, convergence, generated program correctness or inference speed.
