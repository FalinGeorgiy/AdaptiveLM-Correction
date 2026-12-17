# What would establish scaling?

## Check repeatability first

At widths 1024 and 2048 a different final model after changing execution mode could come from run-to-run variation or from the change in execution. Head dimension, number of blocks and width also change together across shapes. A single eager and graph trajectory cannot identify the cause. The initial weights and bytes agree.

The [diagnostic](replay_diagnostic.py) is prepared for a separate experiment. It has no recorded GPU results. Use the same software and verified training input as the [size screen](replay_scale.md). Run each command in its own process. Only the first invocation needs public downloads if the cache is empty.

```sh
python -Bu -m replay_diagnostic corpus --download
python -Bu -m replay_diagnostic corpus --strict
```

At 303M run eager, graph, graph, eager from identical weights and reset seeds. Check SHA-256 after eight eager updates, before any capture, and after 48 updates. Compare both within-backend pairs before comparing across backends. Record the first different scalar loss. Equal scalar losses cannot certify equal weights. If any step-eight hashes differ, capture cannot explain that early difference. If same-backend repeats differ, measure that baseline variation before attributing anything to replay. If only across-backend comparisons differ after capture, isolate operations one at a time. The second diagnostic changes both deterministic settings and attention implementation. Its outcome alone cannot separate them. Report unsupported deterministic operations as failures. Hashing and synchronized loss reads make these diagnostic times unsuitable for a performance claim.

## Test a falsifiable alternative

All nine short lookaheads preferred four blocks in the small graph study. Full depth consistently led four at equal steps from step 768, well before the first probe at 2,048. Those independent full-depth trajectories do not tell us what would have happened after growing the shallow model. Starting at eight blocks is a plausible hypothesis because it beat all growing schedules on terminal development BPB at the three small seeds. That observation selected the proposal and cannot serve as confirmation.

1. On development, find a horizon where full depth clearly beats both fixed four and fixed eight at matched time. Increase the stream with deduplicated files if needed. If a smaller model still wins, retain that negative result. Freeze a common BPB and accuracy target before confirmation.
2. Compare continuing at eight against adding four identity blocks from shared early checkpoints. Preserve optimizer buffers, update ages, input cursor and RNG. Examine both short and longer continuations at equal clock budgets. Include switch transients and probe overhead. Work out whether early probes predict the longer decision more reliably than an always-stay rule.
3. Compare the selected policy to fixed depths, a simple fixed schedule, matched full depth and a conventional full model with independent initialization. Use equal development tuning budgets for LR, warm-up and initialization. Balance backend order and verify identical inputs. Report both execution modes if repeatability is uncertain.
4. Freeze the policy and thresholds. Use fresh paired seeds with counterbalanced order, at least three for screening. Choose replication count from development variability for a specified precision. Use separate projects for the final test. Count every miss, time every evaluation and require a verified usable full checkpoint. Report paired time ratios only where both hit and include all failures alongside them.
5. Repeat on 114M, 303M and 1B with longer sequences, a modern head dimension and code tokenization. A fixed number of bytes gives dramatically different training exposure per parameter. Measure both useful quality and throughput. Add held-out executable code checks before any claim about code generation.

The large-model runs so far measure only the start of training. No additional GPU allocation follows from this plan.
