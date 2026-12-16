# Eight-byte readout experiment

This study reuses the training and development data of [D](horizon_protocol.md). E replaces the test set with 64 different 129-byte windows per file from four other zlib and GoogleTest files. Remove exact duplicates against A through D. Test only the step-96 model of each declared arm. Four new seeds, paired training order and reversed arm order are fixed in [extended_design.py](extended_design.py). The E test has 32,768 targets. Dependence within projects remains.

## Development evidence

On D validation, the four-byte table gave 2.74464 BPB. For eight bytes, keeping 1,536, 2,048 or 3,072 entries per length from length 3 onward gave 2.71793, 2.69269 and 2.67694 respectively. The last trial used 2,048 at length 3. Use a layout that fits in 15 blocks, with 14,336 entries in total. The resulting eight-byte table gave 2.68373 BPB, matching the initialized Transformer to five decimals. Positive-gain selection may retain fewer entries on other corpora.

Local validation-only AdamW pilots used seed 185701 and cosine decay over 96 compact steps without temperature scaling. Peak rates 1.5e-7, 5e-7 and 1e-6 yielded 2.74911, 2.77094 and 2.80862 BPB for four bytes. The first two rates yielded 2.72568 and 2.82161 for eight bytes. The eight-byte table assigned too much confidence on D validation. Multiplying its logits by 0.80, 0.85, 0.90, 0.95 and 1.00 yielded 2.59077, 2.60270, 2.62296, 2.65031 and 2.68373 BPB. Lower training loss favored sharpening. D validation informed these choices and cannot provide an independent estimate of generalization.

## Fixed comparison

Use two attention stages to copy seven lags, then implement the suffix lookup with the feed-forward blocks. The initial model has width 256 and 15 layers (11,995,392 parameters). Every arm gets the same eight-byte estimator, projection and a 0.80 multiplier on the output head at scoring and export. Use unscaled weights during training. All arms see three identical shuffled epochs, 96 AdamW steps, batch 32 and 128 targets per window. Keep the cosine schedule, timing boundaries and interval criteria of D. Fix compact peak rate at 1.5e-7, keep training-only KL calibration at the first full-width step, restart optimizer state on expansion.

Compare **late** (80 compact, 16 full-width updates) to **wide** (all 96 at full width). Also train **compact** throughout as a cost control, always last. Timing for that arm may depend on run order. Report first full-width validation score at or below 2.590, including step zero, and record misses. The primary endpoint is the complete schedule. Require faster training, no increase in validation or test BPB and no drop in test accuracy, with the paired interval gate defined for D. Compare each treatment only within its own experiment. D and E differ in several ways, including test data, and cannot isolate a single change. Test scores are excluded from all parameter choices.
