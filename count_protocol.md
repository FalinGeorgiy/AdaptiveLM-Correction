# Training-only initialization from byte counts

## Question

Can the same six-block Transformer reach the original training quality sooner if we initialize part of its weights with byte statistics? This is a comparison of complete training recipes. The model architecture, forward pass, optimizer family, tokenization and training files stay fixed. The initialization, peak learning rate and number of updates change. We do not claim a faster optimizer step.

## Design fixed before the paired runs

Use the two previously studied file splits with the same window hashes. Pilot seed 660 used training and validation for development. A bigram-only initialization fell short on validation split B. We then used two input bytes, tested three learning rates and selected 0.00075 for the four-epoch recipe based on validation accuracy. Both splits are known from earlier work. New seeds address initialization and ordering variability, not generalization to unseen projects.

| Split | Full first | Count first |
|---|---|---|
| A | 671, 674 | 672, 673 |
| B | 682, 683 | 681, 684 |

- Full training uses the original random initialization, 12 epochs, 96 updates and peak learning rate 0.002.
- Count initialization uses four epochs, 32 updates and peak learning rate 0.00075. Build the initializer independently inside every run using only its 256 training windows. There are no pretrained weights, additional corpora or teacher outputs. All parameters are trainable. Use the same batch stream as the full run through epoch four. Check the original weight digest before initialization and the cumulative hash of training windows after each shared epoch.
- Both use batch size 32, context 128, FP32 parameters, eight warm-up updates, cosine decay, AdamW and gradient clipping at one. Use the same compiled training loop. Time from creation of the model through the last validation, including counting, factorization, conversion to device arrays, optimizer setup and all four validations for the candidate. Warm up both paths before measuring. Exclude loading the shared corpus, final testing, export and checkpoint checks. Save each run and verify the restored weights and test scores.
- Report the standalone smoothed conditional table and the initialized network before AdamW separately. These make the statistical contribution visible. Neither is used to select checkpoints. The table stores the same retained contexts as the initializer.

## Success conditions

For each paired seed, time the full model up to the **first** epoch with validation BPB at most its best validation BPB plus 0.03. Keep this earlier, more favorable baseline time from the previous protocol. Charge the candidate its **entire four-epoch run**, even if it already reaches the target at initialization. Report the ratio of these times for each pair and the median of those ratios per split. Also report total 12-epoch times.

For a strict win in a pair, the entire candidate run must be faster than the baseline time to target. Its final validation BPB must be at most the best full validation BPB. Its final test BPB must be no higher and its next-byte test accuracy no lower than the full run's final checkpoint. There is no quality tolerance in these three checks. A split passes only if every pair passes. Report all runs, including any misses. No test-based checkpoint selection, retuning or removal of slow pairs.

The benchmark covers a small byte model and repeated windows of C and C++ on one Apple GPU. The table pass is extra work over the training data. A lower BPB here does not establish program correctness, cost savings on other hardware or scaling to large token vocabularies.
