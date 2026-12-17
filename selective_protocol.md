# Selective updates against fixed prefixes

This is a development study from scratch. Use the same verified public C/C++ mixture, with signal for reporting and no access to watch or test. No distillation. Hold the 1B model out. A result on a short run cannot establish convergence, instruction following, executable code quality or a transferable large-scale speedup.

## Frozen small study

Use one allocation per seed from 171137, 373397, 571399 and 771427. Both order pairs reverse all eight arms, as specified by [the plan](selective_plan.py). Use width 96, four heads, twelve resident blocks, 1,399,104 parameters, the existing initialization with identity blocks after the first four, BF16 autocast, fused AdamW with norm clipping at one and deterministic algorithms. Each arm sees the same permuted 6,144 balanced batches of 64 windows per seed, 128 next-byte targets per window. Peak LR 0.003 with 128-step warm-up and the previous cosine schedule. Score every 256 updates.

All arms share a CPU starting state within a seed. Use fixed 4, 5, 6, 10 and 12 active blocks. Evaluate three candidates using all twelve at every validation and export.

* **every8** is the primary selective schedule. Train all twelve every eighth update and only the lower four otherwise. Average five blocks per training update.
* **every4** trains all twelve every fourth update and four otherwise. Average six blocks per update.
* **freeze** trains everything for one eighth of the stream, then freezes embeddings, positions and the bottom ten blocks. Compute the full forward and train the last two blocks, final norm and head. No gradients flow below the frozen boundary.

Use independent CUDA graphs for each route with shared weight and optimizer storage and one device LR. Eight eager warm-up updates per route are included. Keep inactive gradients absent. Check every AdamW counter against its intended number of updates. The checkpoint includes the full resident model even for fixed prefixes. Score fixed prefixes at their own depth. Time model copy, hashing, setup, capture, switching, all training and scoring, saving, reloading and rescoring. Exclude shared downloads, preprocessing, initial CPU base construction and a disposable warm-up. Never combine execution-only savings with a selective-training claim.

## Endpoints

Per paired seed set the accuracy floor to the best fixed final accuracy minus 0.020 absolute. This uses the user's allowance of two percentage points. Require each method to meet that floor on **every seed**. The comparator for each seed is the fastest qualifying fixed prefix through verified reload. The primary schedule must finish strictly faster on all paired seeds and meet the floor on each. Report ratios to fixed six, ten and full separately. Select the fastest single eligible method by median verified pass time as exploratory only. No replacement of misses, seed substitutions, significance claim or policy changes using these outcomes. Report BPB even for qualifying models. Report old small-model joint checks (67% and ≤1.65 BPB) descriptively. Only final checkpoints are exported. No verified time-to-target is inferred from intermediate checks.

For the larger diagnostic, use the same eight arms, four seeds, ordering, comparison and two-point rule. Compare token accuracy within that study only. The context and tokenizer differ, so no pooling with the byte results or cross-size quality claim. Width 1408 with 11 heads, 12 blocks, vocabulary 4096, 1,024 batches of 8, 128 input positions, peak LR 0.0003, checks every 128 updates. Separate implementation details must be frozen before submission. This is a systems and early-training check, even on a positive result.

Use the same software as [the depth study](replay_depth.md). Run each command in its own empty working directory with sources on PYTHONPATH. Replace SEED by a listed integer. Training downloads public archives only when explicitly invoked.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -Bu -m selective_train small SEED
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -Bu -m selective_train tokens SEED
```
