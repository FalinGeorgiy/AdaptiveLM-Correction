# Does a slower learning curve justify enabling the remaining layers?

## Design fixed before the GPU runs

Compare three schedules for one full pass over 65,536 distinct windows of 129 bytes. Use equal amounts of C from Git v2.47.1 and C++ from RocksDB v9.7.3. Predict the next byte at all 128 positions, eight rows per step, 8,192 updates (8,388,608 targets). Exclude exact duplicate rows across partitions. Partition by file, reserving separate signal (32,768 targets), watch (65,536) and test (262,144) data. File and archive selection are in [auto_data.py](auto_data.py). Similar code can still occur across files.

Use seed 425863. Run auto, four, full in this order at width 768 and depth 16 (113,849,856 parameters). The scale check uses the same rows, seed and rules, width 1,024 and depth 24 (302,868,480 parameters), reversing this order. Compare within size only. Use all registered runs, including failures. One seed per size has no seed uncertainty estimate. Time permitting, repeat the complete triplet on independent seeds in a separate study.

- **Four** keeps four trainable blocks throughout. All other blocks stay at identity in the saved weights.
- **Full** trains every block from the first update.
- **Auto** evaluates both validation sets every 256 updates like the controls. At update t from 2,048 onward, check if signal BPB at t minus 1,024 updates exceeds current signal BPB by less than 0.10. Two successive hits enable all remaining blocks on the next step. There is no forced expansion. This heuristic signals slowing progress, which can reflect optimizer dynamics as well as insufficient capacity. The threshold is exploratory, informed by the earlier four-block trajectory on other projects. The controller does not observe the watch or test scores.

All arms share the same initial weights within size, with identity residuals above block four. Use AdamW with the existing betas, clipping, FP32 parameters and FP16 autocast. Warm up to 0.0003 for 128 steps, hold it through step 6,144, then cosine decay to 0.00003. In both full and auto, the upper blocks use the same local warm-up multiplier min(age / 128, 1) / sqrt(depth minus four) on their base rate and decoupled weight decay step. Lower layers keep their optimizer state. Score through all blocks. Check equivalence of logits on a probe before activating. Check every optimizer counter and verify reloaded weights and watch scores.

## Success and failure

1. **Capacity diagnostic.** Compare full and auto separately against four on the independent watch split at equal steps. Record the first point in a sequence of three consecutive grid evaluations with at least 0.005 lower BPB and no lower accuracy. In auto consider only points after activation. Show whether the lead holds through the last point and whether test BPB and accuracy agree. This is a descriptive crossover on this schedule. Missing the criterion does not establish that four blocks will always suffice.
2. **End-to-end comparison.** Require that auto reaches full depth, uses less time through verified reload than full and has no higher watch or test BPB and no lower test accuracy. Report these comparisons separately against four. A four-only outcome cannot qualify as full-size training.
3. **Time to quality.** Record the first watch BPB at or below 1.80 at any depth and separately at full active depth. Report misses. These times run through the measurement only. Training time includes setup and all validations. The primary timer also covers state verification, checkpoint writing, loading and rescoring watch. Exclude shared downloads, preprocessing, warm-up, final test scoring and metric export. Record peak allocated GPU memory during fitting. Time can depend on disk cache, fixed order, power and shared system load.

Freeze all three runs before scoring test. Keep the two sizes separate. Do not select settings from test scores. No convergence or code generation claim follows from a single fixed training budget. A comparison with independently tuned conventional initializations and a multi-seed test on longer tokenized sequences would be required for broader claims.
